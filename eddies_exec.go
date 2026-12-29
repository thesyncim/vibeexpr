package exprjit

import (
	"encoding/binary"
	"math/bits"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/thesyncim/vibemem/memlife"
)

const (
	defaultEddiesProfileRows       = 1024
	defaultEddiesReprofileInterval = 64
	defaultEddiesMaxCachedPerms    = 64
	defaultEddiesMinCostNs         = 1e-3
	eddiesMaxDirectPerm            = 20
)

// EddiesConjunct defines one pure boolean predicate DAG over shared input
// columns for adaptive conjunct reordering in EddiesExecutor.
type EddiesConjunct struct {
	Nodes    []Node
	Root     int32
	CostHint float64
}

// EddiesConfig configures an EddiesExecutor.
type EddiesConfig struct {
	// ProfileRows sets the number of leading rows measured per conjunct on each
	// profiling morsel. Defaults to 1024 when <= 0.
	ProfileRows int
	// ReprofileInterval specifies how many morsels elapse between reprofiling
	// passes so mid-scan regime shifts are detected and adapted automatically.
	// Defaults to 64 when <= 0.
	ReprofileInterval int
	// MorselRows sets the chunk size executed per morsel.
	// Defaults to MorselRows (16384) when <= 0.
	MorselRows int
	// MaxCachedPerms bounds compiled permutation programs retained by the
	// executor. Defaults to 64 when <= 0.
	MaxCachedPerms int
	// ScratchPool optionally supplies an OffHeapScratchPool.
	ScratchPool *OffHeapScratchPool
}

// EddiesStats snapshots adaptive conjunct-reordering telemetry.
type EddiesStats struct {
	MorselsTotal        uint64
	ProfiledMorsels     uint64
	ReorderCount        uint64
	InitialOrderIdx     uint64
	SelectedOrderIdx    uint64
	ConjunctSelectivity []float64
	ConjunctCostNs      []float64
}

type eddiesPermKey struct {
	queryFP uint64
	permID  uint64
}

type eddiesConjKey struct {
	queryFP uint64
	idx     int
}

type eddiesPermEntry struct {
	cp       *CompiledProgram
	refs     atomic.Int64
	retired  atomic.Bool
	released atomic.Bool
}

func (e *eddiesPermEntry) acquire() bool {
	if e == nil || e.retired.Load() {
		return false
	}
	e.refs.Add(1)
	if e.retired.Load() {
		e.releaseRef()
		return false
	}
	return true
}

func (e *eddiesPermEntry) releaseRef() {
	if e == nil {
		return
	}
	if e.refs.Add(-1) == 0 && e.retired.Load() {
		e.drop()
	}
}

func (e *eddiesPermEntry) retire() {
	if e == nil {
		return
	}
	e.retired.Store(true)
	if e.refs.Load() == 0 {
		e.drop()
	}
}

func (e *eddiesPermEntry) drop() {
	if e.released.CompareAndSwap(false, true) && e.cp != nil {
		e.cp.Release()
	}
}

type eddiesQueryState struct {
	conjuncts           []EddiesConjunct
	aggProg             Program
	morselsSinceProfile atomic.Uint64
	hasSelected         bool
	initialOrderIdx     uint64
	selectedOrderIdx    uint64
	selectedOrder       []int
	selectivity         []float64
	costNs              []float64
}

func (qs *eddiesQueryState) matches(conjuncts []EddiesConjunct, aggProg *Program) bool {
	if len(qs.conjuncts) != len(conjuncts) || !qs.aggProg.Equal(aggProg) {
		return false
	}
	for i := range conjuncts {
		a, b := qs.conjuncts[i], conjuncts[i]
		if a.Root != b.Root || !slices.Equal(a.Nodes, b.Nodes) {
			return false
		}
	}
	return true
}

type eddiesScratch struct {
	order      []int
	sel        []float64
	cost       []float64
	ranks      []float64
	nodes      [MaxOps]Node
	aggs       [MaxAggs]AggSpec
	shiftNull  [MaxCols][]uint64
	shiftALP   [MaxCols][]uint64
	morselIn   EvalInput
	profileIn  EvalInput
	morselRes  EvalResult
	profileRes EvalResult
}

func (s *eddiesScratch) ensureLen(k int) {
	if cap(s.order) < k {
		s.order = make([]int, k)
	} else {
		s.order = s.order[:k]
	}
	if cap(s.sel) < k {
		s.sel = make([]float64, k)
	} else {
		s.sel = s.sel[:k]
	}
	if cap(s.cost) < k {
		s.cost = make([]float64, k)
	} else {
		s.cost = s.cost[:k]
	}
	if cap(s.ranks) < k {
		s.ranks = make([]float64, k)
	} else {
		s.ranks = s.ranks[:k]
	}
}

// EddiesExecutor executes conjunctive filter+aggregate queries with adaptive
// Eddies-style conjunct reordering: on profiling morsels it measures per-conjunct
// selectivity and ns/row cost, ranks predicates by Hellerstein's
// (1 - selectivity) / cost metric, caches compiled SQL-3VL-equivalent AND
// permutations in CodeCache, and re-profiles periodically to adapt to mid-scan
// regime shifts.
//
// All pooling uses memlife.Pool (zero raw sync.Pool, zero unsafe). Safe for
// concurrent use across goroutines.
type EddiesExecutor struct {
	cfg         EddiesConfig
	cache       *CodeCache
	ownsCache   bool
	scratchPool memlife.Pool[eddiesScratch]

	mu         sync.RWMutex
	queries    map[uint64]*eddiesQueryState
	perms      map[eddiesPermKey]*eddiesPermEntry
	permOrder  []eddiesPermKey
	conjProgs  map[eddiesConjKey]*eddiesPermEntry
	conjOrder  []eddiesConjKey
	lastSel    []float64
	lastCostNs []float64

	morselsTotal     atomic.Uint64
	profiledMorsels  atomic.Uint64
	reorderCount     atomic.Uint64
	initialOrderIdx  atomic.Uint64
	selectedOrderIdx atomic.Uint64

	closed atomic.Bool
}

// NewEddiesExecutor constructs an EddiesExecutor backed by cache (creating and
// owning a new CodeCache when cache is nil). Unset cfg fields receive defaults
// (ProfileRows=1024, ReprofileInterval=64, MorselRows=16384, MaxCachedPerms=64).
func NewEddiesExecutor(cache *CodeCache, cfg EddiesConfig) (*EddiesExecutor, error) {
	if cfg.ProfileRows <= 0 {
		cfg.ProfileRows = defaultEddiesProfileRows
	}
	if cfg.ReprofileInterval <= 0 {
		cfg.ReprofileInterval = defaultEddiesReprofileInterval
	}
	if cfg.MorselRows <= 0 {
		cfg.MorselRows = MorselRows
	}
	if cfg.MaxCachedPerms <= 0 {
		cfg.MaxCachedPerms = defaultEddiesMaxCachedPerms
	}

	ownsCache := false
	if cache == nil {
		cache = NewCodeCache(0)
		ownsCache = true
	}

	e := &EddiesExecutor{
		cfg:       cfg,
		cache:     cache,
		ownsCache: ownsCache,
		queries:   make(map[uint64]*eddiesQueryState),
		perms:     make(map[eddiesPermKey]*eddiesPermEntry),
		conjProgs: make(map[eddiesConjKey]*eddiesPermEntry),
	}
	e.scratchPool = memlife.NewPool(
		func() *eddiesScratch { return &eddiesScratch{} },
		func(s *eddiesScratch) bool { return s != nil },
	)
	return e, nil
}

// Close releases all cached compiled handles and any CodeCache owned by e.
// Idempotent and safe on a nil receiver.
func (e *EddiesExecutor) Close() error {
	if e == nil || !e.closed.CompareAndSwap(false, true) {
		return nil
	}
	e.mu.Lock()
	for k, entry := range e.perms {
		entry.retire()
		delete(e.perms, k)
	}
	e.permOrder = nil
	for k, entry := range e.conjProgs {
		entry.retire()
		delete(e.conjProgs, k)
	}
	e.conjOrder = nil
	e.queries = nil
	e.mu.Unlock()

	if e.ownsCache && e.cache != nil {
		return e.cache.Close()
	}
	return nil
}

// Stats returns a snapshot of adaptive conjunct-reordering telemetry.
func (e *EddiesExecutor) Stats() EddiesStats {
	if e == nil {
		return EddiesStats{}
	}
	e.mu.RLock()
	sel := slices.Clone(e.lastSel)
	cost := slices.Clone(e.lastCostNs)
	e.mu.RUnlock()
	return EddiesStats{
		MorselsTotal:        e.morselsTotal.Load(),
		ProfiledMorsels:     e.profiledMorsels.Load(),
		ReorderCount:        e.reorderCount.Load(),
		InitialOrderIdx:     e.initialOrderIdx.Load(),
		SelectedOrderIdx:    e.selectedOrderIdx.Load(),
		ConjunctSelectivity: sel,
		ConjunctCostNs:      cost,
	}
}

// EvalConjunctAgg executes a conjunctive filter and aggregate over in using
// adaptive Eddies conjunct reordering. Preserves exact SQL 3VL semantics
// across all permutations because AND is commutative and associative under 3VL.
func (e *EddiesExecutor) EvalConjunctAgg(conjuncts []EddiesConjunct, aggProg *Program, in *EvalInput, res *EvalResult) error {
	if e == nil || aggProg == nil || in == nil || res == nil {
		return ErrBounds
	}
	if e.closed.Load() {
		return ErrCacheClosed
	}
	if !isAdaptiveAggSink(aggProg.Sink) {
		return ErrInvalidIR
	}

	*res = EvalResult{}

	// No conjuncts: execute aggProg directly through the cache.
	if len(conjuncts) == 0 {
		vp, err := VerifyIR(aggProg)
		if err != nil {
			return err
		}
		if err := checkInputColumns(vp, in); err != nil {
			return err
		}
		if in.RowCount == 0 {
			return nil
		}
		e.morselsTotal.Add(1)
		return e.cache.EvalVerified(vp, in, res)
	}

	k := len(conjuncts)
	var colMeta eddiesColMeta
	if err := inspectEddiesCols(conjuncts, aggProg, &colMeta); err != nil {
		return err
	}
	if in.RowCount < 0 {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	if err := checkEddiesInputBounds(&colMeta, in); err != nil {
		return err
	}

	sc := e.scratchPool.Get()
	defer e.scratchPool.Put(sc)
	sc.ensureLen(k)

	qfp := computeEddiesQueryFP(conjuncts, aggProg)

	qs := e.getOrCreateQueryState(qfp, conjuncts, aggProg)

	morselSize := e.cfg.MorselRows
	if colMeta.compMask != 0 && (morselSize&63) != 0 {
		// Keep compressed byte offsets and null bitmap words aligned on morsels.
		morselSize = (morselSize + 63) &^ 63
	}
	reprofInterval := uint64(e.cfg.ReprofileInterval)

	for off := 0; off < in.RowCount; off += morselSize {
		chunk := min(morselSize, in.RowCount-off)
		e.morselsTotal.Add(1)

		var needProfile bool
		var curPermID uint64
		var curOrderValid bool

		e.mu.RLock()
		if !qs.hasSelected || qs.morselsSinceProfile.Load() >= reprofInterval {
			needProfile = true
		} else {
			curPermID = qs.selectedOrderIdx
			curOrderValid = len(qs.selectedOrder) == k
			if curOrderValid {
				copy(sc.order, qs.selectedOrder)
			}
		}
		e.mu.RUnlock()

		if needProfile {
			profileRows := min(chunk, e.cfg.ProfileRows)
			if err := e.profileConjuncts(qfp, conjuncts, &colMeta, in, off, profileRows, sc); err != nil {
				return err
			}
			rankConjuncts(k, sc.sel, sc.cost, sc.order, sc.ranks)
			newPermID := eddiesPermID(sc.order)

			e.mu.Lock()
			if !qs.hasSelected {
				qs.hasSelected = true
				qs.initialOrderIdx = 0
				qs.selectedOrderIdx = newPermID
				qs.selectedOrder = append(qs.selectedOrder[:0], sc.order...)
				e.initialOrderIdx.Store(0)
				e.selectedOrderIdx.Store(newPermID)
				if newPermID != 0 {
					e.reorderCount.Add(1)
				}
			} else if newPermID != qs.selectedOrderIdx {
				qs.selectedOrderIdx = newPermID
				qs.selectedOrder = append(qs.selectedOrder[:0], sc.order...)
				e.selectedOrderIdx.Store(newPermID)
				e.reorderCount.Add(1)
			} else {
				qs.selectedOrder = append(qs.selectedOrder[:0], sc.order...)
			}
			qs.morselsSinceProfile.Store(0)
			copy(qs.selectivity, sc.sel)
			copy(qs.costNs, sc.cost)
			if cap(e.lastSel) < k {
				e.lastSel = make([]float64, k)
			} else {
				e.lastSel = e.lastSel[:k]
			}
			if cap(e.lastCostNs) < k {
				e.lastCostNs = make([]float64, k)
			} else {
				e.lastCostNs = e.lastCostNs[:k]
			}
			copy(e.lastSel, sc.sel)
			copy(e.lastCostNs, sc.cost)
			e.mu.Unlock()

			curPermID = newPermID
			curOrderValid = true
			e.profiledMorsels.Add(1)
		} else {
			qs.morselsSinceProfile.Add(1)
		}

		if !curOrderValid {
			for i := range k {
				sc.order[i] = i
			}
			curPermID = 0
		}

		entry, err := e.getOrCompilePerm(qfp, curPermID, conjuncts, aggProg, sc.order, colMeta.numCols, sc)
		if err != nil {
			return err
		}

		buildEddiesMorselInput(in, &colMeta, off, chunk, &sc.shiftNull, &sc.shiftALP, &sc.morselIn)
		sc.morselRes = EvalResult{}
		evalErr := evalEddiesProgram(entry.cp, &sc.morselIn, &sc.morselRes)
		entry.releaseRef()
		if evalErr != nil {
			return evalErr
		}
		mergeAggResult(res, &sc.morselRes, aggProg)
	}
	return nil
}

type eddiesColMeta struct {
	numCols   int
	usedMask  uint32
	f64Mask   uint32
	compMask  uint32
	compWidth [MaxCols]uint8
}

func (m *eddiesColMeta) recordNode(n Node) error {
	switch n.Op {
	case OpColRef:
		if int(n.Col) >= MaxCols {
			return ErrInvalidIR
		}
		bit := uint32(1) << uint(n.Col)
		m.usedMask |= bit
		if int(n.Col)+1 > m.numCols {
			m.numCols = int(n.Col) + 1
		}
	case OpF64ColRef:
		if int(n.Col) >= MaxCols {
			return ErrInvalidIR
		}
		bit := uint32(1) << uint(n.Col)
		m.usedMask |= bit
		m.f64Mask |= bit
		if int(n.Col)+1 > m.numCols {
			m.numCols = int(n.Col) + 1
		}
	case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR, OpColRefALP:
		if int(n.Col) >= MaxCols || !isValidPackedWidth(n.Mask) {
			return ErrInvalidIR
		}
		bit := uint32(1) << uint(n.Col)
		m.usedMask |= bit
		m.compMask |= bit
		m.compWidth[n.Col] = uint8(n.Mask)
		if int(n.Col)+1 > m.numCols {
			m.numCols = int(n.Col) + 1
		}
	}
	return nil
}

func inspectEddiesCols(conjuncts []EddiesConjunct, aggProg *Program, m *eddiesColMeta) error {
	*m = eddiesColMeta{numCols: aggProg.NumCols}
	if m.numCols < 0 || m.numCols > MaxCols {
		return ErrInvalidIR
	}
	for i := range conjuncts {
		c := &conjuncts[i]
		if len(c.Nodes) == 0 || c.Root < 0 || int(c.Root) >= len(c.Nodes) {
			return ErrInvalidIR
		}
		for _, n := range c.Nodes {
			if err := m.recordNode(n); err != nil {
				return err
			}
		}
	}
	for _, n := range aggProg.Nodes {
		if err := m.recordNode(n); err != nil {
			return err
		}
	}
	return nil
}

func computeEddiesQueryFP(conjuncts []EddiesConjunct, aggProg *Program) uint64 {
	var buf [32]byte
	var d xxhash.Digest
	d.Reset()
	binary.LittleEndian.PutUint32(buf[0:4], uint32(len(conjuncts)))
	_, _ = d.Write(buf[:4])
	for i := range conjuncts {
		c := &conjuncts[i]
		binary.LittleEndian.PutUint32(buf[0:4], uint32(len(c.Nodes)))
		binary.LittleEndian.PutUint32(buf[4:8], uint32(c.Root))
		_, _ = d.Write(buf[:8])
		for j := range c.Nodes {
			n := &c.Nodes[j]
			buf[0] = byte(n.Op)
			buf[1] = n.Col
			buf[2] = 0
			buf[3] = 0
			binary.LittleEndian.PutUint32(buf[4:8], uint32(n.A))
			binary.LittleEndian.PutUint32(buf[8:12], uint32(n.B))
			binary.LittleEndian.PutUint32(buf[12:16], uint32(n.C))
			binary.LittleEndian.PutUint64(buf[16:24], uint64(n.Imm))
			binary.LittleEndian.PutUint64(buf[24:32], n.Mask)
			_, _ = d.Write(buf[:32])
		}
	}
	binary.LittleEndian.PutUint64(buf[0:8], aggProg.Fingerprint())
	_, _ = d.Write(buf[:8])
	return d.Sum64()
}

func (e *EddiesExecutor) getOrCreateQueryState(qfp uint64, conjuncts []EddiesConjunct, aggProg *Program) *eddiesQueryState {
	e.mu.RLock()
	qs, ok := e.queries[qfp]
	e.mu.RUnlock()
	if ok && qs.matches(conjuncts, aggProg) {
		return qs
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if qs, ok := e.queries[qfp]; ok && qs.matches(conjuncts, aggProg) {
		return qs
	}
	k := len(conjuncts)
	snap := make([]EddiesConjunct, k)
	for i, c := range conjuncts {
		nodes := make([]Node, len(c.Nodes))
		copy(nodes, c.Nodes)
		snap[i] = EddiesConjunct{
			Nodes:    nodes,
			Root:     c.Root,
			CostHint: c.CostHint,
		}
	}
	qs = &eddiesQueryState{
		conjuncts:     snap,
		aggProg:       aggProg.clone(),
		selectedOrder: make([]int, k),
		selectivity:   make([]float64, k),
		costNs:        make([]float64, k),
	}
	e.queries[qfp] = qs
	return qs
}

func (e *EddiesExecutor) profileConjuncts(qfp uint64, conjuncts []EddiesConjunct, colMeta *eddiesColMeta, in *EvalInput, off, profileRows int, sc *eddiesScratch) error {
	if profileRows <= 0 {
		for i := range conjuncts {
			sc.sel[i] = 1.0
			sc.cost[i] = defaultEddiesMinCostNs
		}
		return nil
	}

	buildEddiesMorselInput(in, colMeta, off, profileRows, &sc.shiftNull, &sc.shiftALP, &sc.profileIn)

	for i := range conjuncts {
		entry, err := e.getOrCompileConjunct(qfp, i, &conjuncts[i], colMeta.numCols, sc)
		if err != nil {
			return err
		}

		// Time the conjunct with a short adaptive loop if a single eval completes
		// too fast for reliable clock resolution.
		const targetNs = 2000
		const maxReps = 8
		var matched uint64
		var elapsed int64
		reps := 0
		start := time.Now()
		for {
			sc.profileRes = EvalResult{}
			evalErr := evalEddiesProgram(entry.cp, &sc.profileIn, &sc.profileRes)
			if evalErr != nil {
				entry.releaseRef()
				return evalErr
			}
			matched = sc.profileRes.Count
			reps++
			elapsed = time.Since(start).Nanoseconds()
			if elapsed >= targetNs || reps >= maxReps {
				break
			}
		}
		entry.releaseRef()

		sc.sel[i] = float64(matched) / float64(profileRows)
		costPerRow := float64(elapsed) / float64(profileRows*reps)
		if costPerRow <= 0 {
			if conjuncts[i].CostHint > 0 {
				costPerRow = conjuncts[i].CostHint
			} else {
				costPerRow = defaultEddiesMinCostNs
			}
		} else if costPerRow < defaultEddiesMinCostNs {
			costPerRow = defaultEddiesMinCostNs
		}
		sc.cost[i] = costPerRow
	}
	return nil
}

// rankConjuncts sorts conjunct indices in descending order of Hellerstein's
// rank metric: (1 - selectivity) / cost (highest drop-per-nanosecond first).
// Ties preserve original index order deterministically.
func rankConjuncts(k int, sel, cost []float64, order []int, ranks []float64) {
	for i := range k {
		order[i] = i
		c := cost[i]
		if c < defaultEddiesMinCostNs {
			c = defaultEddiesMinCostNs
		}
		drop := 1.0 - sel[i]
		if drop < 0 {
			drop = 0
		}
		ranks[i] = drop / c
	}
	// Insertion sort keeps this zero-alloc and stable for small k.
	for i := 1; i < k; i++ {
		idx := order[i]
		r := ranks[idx]
		j := i - 1
		for j >= 0 && ranks[order[j]] < r {
			order[j+1] = order[j]
			j--
		}
		order[j+1] = idx
	}
}

// eddiesPermID maps a permutation of 0..k-1 to its exact Lehmer-code index
// for k <= 20 (identity permutation == 0) or a 64-bit hash for k > 20.
func eddiesPermID(order []int) uint64 {
	k := len(order)
	if k <= 1 {
		return 0
	}
	if k > eddiesMaxDirectPerm {
		var buf [8]byte
		var d xxhash.Digest
		d.Reset()
		for _, v := range order {
			binary.LittleEndian.PutUint64(buf[:], uint64(v))
			_, _ = d.Write(buf[:])
		}
		return d.Sum64()
	}
	var id uint64
	var fact uint64 = 1
	// Compute Lehmer code right-to-left (zero allocation).
	for i := k - 1; i >= 0; i-- {
		smaller := uint64(0)
		vi := order[i]
		for j := i + 1; j < k; j++ {
			if order[j] < vi {
				smaller++
			}
		}
		id += smaller * fact
		if i > 0 {
			fact *= uint64(k - i)
		}
	}
	return id
}

func (e *EddiesExecutor) getOrCompileConjunct(qfp uint64, idx int, c *EddiesConjunct, numCols int, sc *eddiesScratch) (*eddiesPermEntry, error) {
	key := eddiesConjKey{queryFP: qfp, idx: idx}
	e.mu.RLock()
	entry := e.conjProgs[key]
	if entry != nil && entry.acquire() {
		e.mu.RUnlock()
		return entry, nil
	}
	e.mu.RUnlock()

	if len(c.Nodes) > MaxOps {
		return nil, ErrInvalidIR
	}
	nodes := sc.nodes[:0]
	nodes = append(nodes, c.Nodes...)
	prog := Program{
		Nodes:      nodes,
		NumCols:    numCols,
		FilterNode: int(c.Root),
		ValueNode:  -1,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkCount,
	}
	cp, err := e.cache.Compile(&prog)
	if err != nil {
		return nil, err
	}

	e.mu.Lock()
	if e.closed.Load() {
		e.mu.Unlock()
		cp.Release()
		return nil, ErrCacheClosed
	}
	if existing := e.conjProgs[key]; existing != nil && existing.acquire() {
		e.mu.Unlock()
		cp.Release()
		return existing, nil
	}
	entry = &eddiesPermEntry{cp: cp}
	entry.refs.Store(1)
	e.conjProgs[key] = entry
	e.conjOrder = append(e.conjOrder, key)
	if len(e.conjOrder) > e.cfg.MaxCachedPerms*4 {
		evictKey := e.conjOrder[0]
		e.conjOrder = e.conjOrder[1:]
		if evictKey != key {
			if old := e.conjProgs[evictKey]; old != nil {
				delete(e.conjProgs, evictKey)
				old.retire()
			}
		}
	}
	e.mu.Unlock()
	return entry, nil
}

func (e *EddiesExecutor) getOrCompilePerm(qfp, permID uint64, conjuncts []EddiesConjunct, aggProg *Program, order []int, numCols int, sc *eddiesScratch) (*eddiesPermEntry, error) {
	key := eddiesPermKey{queryFP: qfp, permID: permID}
	e.mu.RLock()
	entry := e.perms[key]
	if entry != nil && entry.acquire() {
		e.mu.RUnlock()
		return entry, nil
	}
	e.mu.RUnlock()

	prog, err := buildOrderedConjunctProgram(conjuncts, aggProg, order, numCols, sc)
	if err != nil {
		return nil, err
	}
	cp, err := e.cache.Compile(&prog)
	if err != nil {
		return nil, err
	}

	e.mu.Lock()
	if e.closed.Load() {
		e.mu.Unlock()
		cp.Release()
		return nil, ErrCacheClosed
	}
	if existing := e.perms[key]; existing != nil && existing.acquire() {
		e.mu.Unlock()
		cp.Release()
		return existing, nil
	}
	entry = &eddiesPermEntry{cp: cp}
	entry.refs.Store(1)
	e.perms[key] = entry
	e.permOrder = append(e.permOrder, key)
	for len(e.permOrder) > e.cfg.MaxCachedPerms {
		evictKey := e.permOrder[0]
		e.permOrder = e.permOrder[1:]
		if evictKey == key {
			e.permOrder = append(e.permOrder, evictKey)
			break
		}
		if old := e.perms[evictKey]; old != nil {
			delete(e.perms, evictKey)
			old.retire()
		}
	}
	e.mu.Unlock()
	return entry, nil
}

func buildOrderedConjunctProgram(conjuncts []EddiesConjunct, aggProg *Program, order []int, numCols int, sc *eddiesScratch) (Program, error) {
	total := len(aggProg.Nodes)
	if len(order) > 1 {
		total += len(order) - 1
	}
	if aggProg.FilterNode >= 0 {
		total++
	}
	for _, idx := range order {
		total += len(conjuncts[idx].Nodes)
	}
	if total > MaxOps {
		return Program{}, ErrInvalidIR
	}

	nodes := sc.nodes[:0]
	filterRoot := int32(-1)
	for _, idx := range order {
		c := &conjuncts[idx]
		off := int32(len(nodes))
		for _, n := range c.Nodes {
			if n.A >= 0 {
				n.A += off
			}
			if n.B >= 0 {
				n.B += off
			}
			if n.C >= 0 {
				n.C += off
			}
			nodes = append(nodes, n)
		}
		root := c.Root + off
		if filterRoot < 0 {
			filterRoot = root
		} else {
			nodes = append(nodes, Binary(OpAnd, filterRoot, root))
			filterRoot = int32(len(nodes) - 1)
		}
	}

	aggOff := int32(len(nodes))
	for _, n := range aggProg.Nodes {
		if n.A >= 0 {
			n.A += aggOff
		}
		if n.B >= 0 {
			n.B += aggOff
		}
		if n.C >= 0 {
			n.C += aggOff
		}
		nodes = append(nodes, n)
	}
	if aggProg.FilterNode >= 0 {
		nodes = append(nodes, Binary(OpAnd, filterRoot, int32(aggProg.FilterNode)+aggOff))
		filterRoot = int32(len(nodes) - 1)
	}

	prog := Program{
		Nodes:      nodes,
		NumCols:    numCols,
		FilterNode: int(filterRoot),
		ValueNode:  aggProg.ValueNode,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       aggProg.Sink,
		FloatMode:  aggProg.FloatMode,
	}
	if prog.ValueNode >= 0 {
		prog.ValueNode += int(aggOff)
	}
	if len(aggProg.Aggs) > 0 {
		aggs := sc.aggs[:len(aggProg.Aggs)]
		for i, a := range aggProg.Aggs {
			if a.ValueNode >= 0 {
				a.ValueNode += aggOff
			}
			aggs[i] = a
		}
		prog.Aggs = aggs
	}
	return prog, nil
}

func evalEddiesProgram(cp *CompiledProgram, in *EvalInput, res *EvalResult) error {
	if cp == nil || cp.vp == nil || res == nil {
		return ErrBounds
	}
	if cp.IsNative() {
		return cp.Eval(in, res)
	}
	// Fallback path: validate only referenced columns via VerifiedProgram.CheckBounds
	// so unused sparse column indices are not checked as int64 columns.
	if err := cp.vp.CheckBounds(in); err != nil {
		return err
	}
	if in.RowCount == 0 {
		return nil
	}
	return cp.vp.Program.evalRows(in, res)
}

func checkEddiesInputBounds(m *eddiesColMeta, in *EvalInput) error {
	if in.RowCount < 0 {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	needWords := (in.RowCount + 63) >> 6
	rem := m.usedMask
	for rem != 0 {
		c := bits.TrailingZeros32(rem)
		bit := uint32(1) << uint(c)
		rem &^= bit
		if (m.f64Mask & bit) != 0 {
			if len(in.F64Cols[c]) < in.RowCount {
				return ErrBounds
			}
		} else if (m.compMask & bit) != 0 {
			needBytes := (in.RowCount*int(m.compWidth[c]) + 7) >> 3
			if len(in.CompressedCols[c]) < needBytes {
				return ErrBounds
			}
			if len(in.ALPExcBitmap[c]) > 0 && (len(in.ALPExcBitmap[c]) < needWords || len(in.ALPExcVals[c]) < in.RowCount) {
				return ErrBounds
			}
		} else if len(in.Cols[c]) < in.RowCount {
			return ErrBounds
		}
		if len(in.ColNulls[c]) > 0 && len(in.ColNulls[c]) < needWords {
			return ErrBounds
		}
	}
	return nil
}

func buildEddiesMorselInput(src *EvalInput, m *eddiesColMeta, off, chunk int, shiftNull, shiftALP *[MaxCols][]uint64, dst *EvalInput) {
	end := off + chunk
	*dst = EvalInput{
		RowCount:          chunk,
		RowBase:           src.RowBase + off,
		ColNoNullMask:     src.ColNoNullMask,
		ParamsI64:         src.ParamsI64,
		ParamsF64:         src.ParamsF64,
		Bitset:            src.Bitset,
		BitsetBits:        src.BitsetBits,
		Bitsets:           src.Bitsets,
		BitsetSlotsBits:   src.BitsetSlotsBits,
		ProbeKeys:         src.ProbeKeys,
		ProbeVals:         src.ProbeVals,
		ProbeOccupied:     src.ProbeOccupied,
		ProbeSlotKeys:     src.ProbeSlotKeys,
		ProbeSlotVals:     src.ProbeSlotVals,
		ProbeSlotOccupied: src.ProbeSlotOccupied,
		BloomBlocks:       src.BloomBlocks,
		BloomBlockMask:    src.BloomBlockMask,
		ALPScale:          src.ALPScale,
	}
	aligned := (off & 63) == 0
	wordOff := off >> 6
	nWords := (chunk + 63) >> 6
	rem := m.usedMask
	for rem != 0 {
		c := bits.TrailingZeros32(rem)
		bit := uint32(1) << uint(c)
		rem &^= bit
		if (m.f64Mask & bit) != 0 {
			dst.F64Cols[c] = src.F64Cols[c][off:end]
		} else if (m.compMask & bit) != 0 {
			w := int(m.compWidth[c])
			byteOff := (off * w) >> 3
			byteEnd := (end*w + 7) >> 3
			dst.CompressedCols[c] = src.CompressedCols[c][byteOff:byteEnd]
			if len(src.ALPExcBitmap[c]) > 0 {
				if aligned {
					dst.ALPExcBitmap[c] = src.ALPExcBitmap[c][wordOff : wordOff+nWords]
				} else {
					shiftALP[c] = shiftNullBitmap(src.ALPExcBitmap[c], off, chunk, shiftALP[c])
					dst.ALPExcBitmap[c] = shiftALP[c]
				}
				dst.ALPExcVals[c] = src.ALPExcVals[c][off:end]
			}
		} else {
			dst.Cols[c] = src.Cols[c][off:end]
		}
		if len(src.ColNulls[c]) > 0 && (src.ColNoNullMask&bit) == 0 {
			if aligned {
				dst.ColNulls[c] = src.ColNulls[c][wordOff : wordOff+nWords]
			} else {
				shiftNull[c] = shiftNullBitmap(src.ColNulls[c], off, chunk, shiftNull[c])
				dst.ColNulls[c] = shiftNull[c]
			}
		}
	}
}

// DictPredKind selects the dictionary-code predicate rewrite mode.
type DictPredKind uint8

const (
	// DictPredEq matches dictionary codes whose string equals target.
	DictPredEq DictPredKind = iota
	// DictPredIn matches dictionary codes whose string is in inSet.
	DictPredIn
	// DictPredPrefix matches dictionary codes whose string starts with target.
	DictPredPrefix
	// DictPredNotEq matches dictionary codes whose string does not equal target
	// under SQL 3VL (NULL codes remain NULL).
	DictPredNotEq
)

func colRefBitPackedNode(col uint8, width uint64) Node {
	return Node{Op: OpColRefBitPacked, Col: col, A: -1, B: -1, C: -1, Mask: width}
}

func makeFalseDictProgram(col uint8, width uint64) *Program {
	return &Program{
		Nodes: []Node{
			colRefBitPackedNode(col, width),
			InBitset64(0, 0, 0),
		},
		NumCols:    int(col) + 1,
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkCount,
	}
}

// RewriteDictPredicate compiles a string predicate over a dictionary-encoded
// bit-packed column into a zero-string-decode integer IR predicate.
//
// The dictionary is scanned once at compile time:
//   - If len(dict) <= 64: emits OpColRefBitPacked(col, width) + OpInBitset64
//     (zero bitmap allocation, zero string comparisons at scan time).
//   - If len(dict) > 64: emits OpColRefBitPacked(col, width) + OpBitsetLookup
//     backed by the returned compact []uint64 bitmap (caller assigns it to
//     EvalInput.Bitset).
//   - Empty match sets return a constant-FALSE predicate (OpInBitset64 mask 0)
//     with nil bitmap while preserving exact SQL 3VL NULL propagation (NULL ->
//     NULL, non-NULL -> FALSE).
func RewriteDictPredicate(dict []string, col uint8, width uint64, kind DictPredKind, target string, inSet []string) (*Program, []uint64, bool) {
	if int(col) >= MaxCols || !isValidPackedWidth(width) || kind > DictPredNotEq {
		return nil, nil, false
	}
	if width < 32 && uint64(len(dict)) > (uint64(1)<<width) {
		return nil, nil, false
	}
	if len(dict) == 0 {
		return makeFalseDictProgram(col, width), nil, true
	}
	if kind == DictPredIn && len(inSet) == 0 {
		return makeFalseDictProgram(col, width), nil, true
	}

	var inMap map[string]struct{}
	if kind == DictPredIn && len(inSet) > 8 {
		inMap = make(map[string]struct{}, len(inSet))
		for _, s := range inSet {
			inMap[s] = struct{}{}
		}
	}

	matches := func(s string) bool {
		switch kind {
		case DictPredEq:
			return s == target
		case DictPredNotEq:
			return s != target
		case DictPredPrefix:
			return strings.HasPrefix(s, target)
		case DictPredIn:
			if inMap != nil {
				_, ok := inMap[s]
				return ok
			}
			for _, candidate := range inSet {
				if s == candidate {
					return true
				}
			}
			return false
		default:
			return false
		}
	}

	if len(dict) <= 64 {
		var mask uint64
		for code, s := range dict {
			if matches(s) {
				mask |= uint64(1) << uint(code)
			}
		}
		p := &Program{
			Nodes: []Node{
				colRefBitPackedNode(col, width),
				InBitset64(0, 0, mask),
			},
			NumCols:    int(col) + 1,
			FilterNode: 1,
			ValueNode:  -1,
			GroupCol:   -1,
			GroupCol2:  -1,
			Sink:       SinkCount,
		}
		return p, nil, true
	}

	var bitmap []uint64
	for code, s := range dict {
		if matches(s) {
			if bitmap == nil {
				bitmap = make([]uint64, (len(dict)+63)>>6)
			}
			bitmap[code>>6] |= uint64(1) << uint(code&63)
		}
	}
	if bitmap == nil {
		return makeFalseDictProgram(col, width), nil, true
	}
	p := &Program{
		Nodes: []Node{
			colRefBitPackedNode(col, width),
			BitsetLookup(0),
		},
		NumCols:    int(col) + 1,
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkCount,
	}
	return p, bitmap, true
}
