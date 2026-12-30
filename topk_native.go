package exprjit

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"github.com/thesyncim/vibemem/memlife"
)

// DynamicTopKConfig configures a self-tightening DynamicTopKExecutor.
type DynamicTopKConfig struct {
	// K is the maximum number of retained rows (must be > 0).
	K int
	// MinMode selects ASC bottom-K (smallest scores) when true, or DESC
	// top-K (largest scores) when false.
	MinMode bool
	// MorselRows sets the number of rows scanned per morsel. Defaults to
	// MorselRows (16384) when <= 0.
	MorselRows int
	// Cache holds compiled native SinkFilterIndices kernels. When nil, an
	// owned CodeCache is created and closed by DynamicTopKExecutor.Close.
	Cache *CodeCache
	// ZoneMaps supplies optional per-morsel (or single global) column bounds
	// used to skip entire morsels via PartialEvalInto once the heap is full.
	ZoneMaps []ZoneMap
}

// DynamicTopKStats records execution telemetry collected by a DynamicTopKExecutor.
type DynamicTopKStats struct {
	MorselsTotal       uint64
	MorselsZoneSkipped uint64
	RowsScanned        uint64
	RowsPassedCutoff   uint64
	CutoffUpdates      uint64
}

type topKScratch struct {
	candIdx      []uint32
	pruneSrc     [MaxOps]Node
	pruneNodes   [MaxOps]Node
	shiftNull    [MaxCols][]uint64
	nullBuf      [MaxCols]*OffHeapUint64Slice
	shiftStrNull [MaxStrViewCols][]uint64
	strNullBuf   [MaxStrViewCols]*OffHeapUint64Slice
}

func (sc *topKScratch) close() {
	if sc == nil {
		return
	}
	for c := range sc.nullBuf {
		if sc.nullBuf[c] != nil {
			sc.nullBuf[c].Release()
			sc.nullBuf[c] = nil
		}
		sc.shiftNull[c] = nil
	}
	for s := range sc.strNullBuf {
		if sc.strNullBuf[s] != nil {
			sc.strNullBuf[s].Release()
			sc.strNullBuf[s] = nil
		}
		sc.shiftStrNull[s] = nil
	}
}

type topKPlanKey struct {
	fp    uint64
	isF64 bool
}

type topKSubPlan struct {
	paramSlot     int
	filtVP        *VerifiedProgram
	warmupFiltVP  *VerifiedProgram
	pruneProg     Program
	pruneConstIdx int
	canFilter     bool
	valNode       Node
	valNodes      []Node
	valRoot       int
}

// DynamicTopKExecutor executes SinkTopKI64 and SinkTopKF64 queries across
// morsels with a self-tightening dynamic cutoff feedback loop:
//
//  1. Once the inline heap holds K entries, the live cutoff is read from root 0.
//  2. On every subsequent morsel, ZoneMap bounds are evaluated via
//     PartialEvalInto against strict (score > cutoff) / (score < cutoff);
//     unsatisfiable morsels are skipped with 0 row scans.
//  3. Surviving morsels are filtered through a cached parameterized
//     SinkFilterIndices program (score >= $cutoff / score <= $cutoff),
//     updating ParamsI64/ParamsF64 in place with zero recompilation.
//  4. Only candidate rows passing the live cutoff enter the inline heap,
//     preserving exact tie-breaking by lowest row index.
//
// Uses zero unsafe and zero raw sync.Pool (pooling is backed by memlife.Pool
// and vibemem off-heap slices).
type DynamicTopKExecutor struct {
	cfg       DynamicTopKConfig
	cache     *CodeCache
	ownsCache bool
	zoneMaps  []ZoneMap
	pool      memlife.Pool[topKScratch]

	planMu sync.RWMutex
	plans  map[topKPlanKey]topKSubPlan

	morselsTotal       atomic.Uint64
	morselsZoneSkipped atomic.Uint64
	rowsScanned        atomic.Uint64
	rowsPassedCutoff   atomic.Uint64
	cutoffUpdates      atomic.Uint64

	closed atomic.Bool
}

// NewDynamicTopKExecutor constructs a DynamicTopKExecutor with validated defaults.
func NewDynamicTopKExecutor(cfg DynamicTopKConfig) (*DynamicTopKExecutor, error) {
	if cfg.K <= 0 {
		return nil, fmt.Errorf("%w: DynamicTopKConfig.K must be > 0, got %d", ErrInvalidIR, cfg.K)
	}
	if cfg.MorselRows <= 0 {
		cfg.MorselRows = MorselRows
	}
	cache := cfg.Cache
	ownsCache := false
	if cache == nil {
		cache = NewCodeCache(0)
		ownsCache = true
	}
	var zms []ZoneMap
	if len(cfg.ZoneMaps) > 0 {
		zms = make([]ZoneMap, len(cfg.ZoneMaps))
		for i, zm := range cfg.ZoneMaps {
			if len(zm.Cols) > 0 {
				cols := make([]ColRange, len(zm.Cols))
				copy(cols, zm.Cols)
				zms[i].Cols = cols
			}
		}
	}
	morselRows := cfg.MorselRows
	e := &DynamicTopKExecutor{
		cfg:       cfg,
		cache:     cache,
		ownsCache: ownsCache,
		zoneMaps:  zms,
		plans:     make(map[topKPlanKey]topKSubPlan),
	}
	e.pool = memlife.NewPool(
		func() *topKScratch {
			return &topKScratch{candIdx: make([]uint32, morselRows)}
		},
		func(s *topKScratch) bool { return s != nil },
	)
	return e, nil
}

// Close releases any CodeCache owned by e. Idempotent and safe on a nil receiver.
func (e *DynamicTopKExecutor) Close() error {
	if e == nil || !e.closed.CompareAndSwap(false, true) {
		return nil
	}
	if e.ownsCache && e.cache != nil {
		return e.cache.Close()
	}
	return nil
}

// Stats returns a snapshot of the executor's cumulative telemetry counters.
func (e *DynamicTopKExecutor) Stats() DynamicTopKStats {
	if e == nil {
		return DynamicTopKStats{}
	}
	return DynamicTopKStats{
		MorselsTotal:       e.morselsTotal.Load(),
		MorselsZoneSkipped: e.morselsZoneSkipped.Load(),
		RowsScanned:        e.rowsScanned.Load(),
		RowsPassedCutoff:   e.rowsPassedCutoff.Load(),
		CutoffUpdates:      e.cutoffUpdates.Load(),
	}
}

// ResetStats zeroes all telemetry counters on e.
func (e *DynamicTopKExecutor) ResetStats() {
	if e == nil {
		return
	}
	e.morselsTotal.Store(0)
	e.morselsZoneSkipped.Store(0)
	e.rowsScanned.Store(0)
	e.rowsPassedCutoff.Store(0)
	e.cutoffUpdates.Store(0)
}

func (e *DynamicTopKExecutor) zoneMapFor(mIdx int) (ZoneMap, bool) {
	if len(e.zoneMaps) == 0 {
		return ZoneMap{}, false
	}
	if len(e.zoneMaps) == 1 {
		return e.zoneMaps[0], true
	}
	if mIdx < len(e.zoneMaps) {
		return e.zoneMaps[mIdx], true
	}
	return ZoneMap{}, false
}

func (e *DynamicTopKExecutor) acquireScratch(morselRows int) *topKScratch {
	sc := e.pool.Get()
	if sc == nil {
		sc = &topKScratch{candIdx: make([]uint32, morselRows)}
	}
	if len(sc.candIdx) < morselRows {
		sc.candIdx = make([]uint32, morselRows)
	}
	return sc
}

func (e *DynamicTopKExecutor) releaseScratch(sc *topKScratch) {
	if sc == nil {
		return
	}
	e.pool.Put(sc)
}

func findFreeParamSlot(paramMask uint16) (int, bool) {
	for s := range MaxParams {
		if (paramMask & (uint16(1) << uint(s))) == 0 {
			return s, true
		}
	}
	return -1, false
}

// buildTopKSubProgs builds:
//   - filtProg: SinkFilterIndices selecting (origFilter AND score >=/<= $paramSlot)
//   - pruneProg: SinkCount selecting (origFilter AND score >/< constCutoff)
//   - constIdx: index of the constant cutoff node inside pruneProg.Nodes
//
// Returns ok=false if adding the synthetic nodes would exceed MaxOps.
func buildTopKSubProgs(scoreProg *Program, isF64, minMode bool, paramSlot int) (filtProg, pruneProg Program, constIdx int, ok bool) {
	extra := 2
	if scoreProg.FilterNode >= 0 {
		extra = 3
	}
	if len(scoreProg.Nodes)+extra > MaxOps || scoreProg.ValueNode < 0 {
		return Program{}, Program{}, -1, false
	}

	valIdx := int32(scoreProg.ValueNode)
	origFilt := int32(scoreProg.FilterNode)

	var paramOp, filtCmpOp, pruneCmpOp Op
	if isF64 {
		paramOp = OpParamF64
		if minMode {
			filtCmpOp, pruneCmpOp = OpF64Le, OpF64Lt
		} else {
			filtCmpOp, pruneCmpOp = OpF64Ge, OpF64Gt
		}
	} else {
		paramOp = OpParamI64
		if minMode {
			filtCmpOp, pruneCmpOp = OpLe, OpLt
		} else {
			filtCmpOp, pruneCmpOp = OpGe, OpGt
		}
	}

	fNodes := make([]Node, len(scoreProg.Nodes), len(scoreProg.Nodes)+extra)
	copy(fNodes, scoreProg.Nodes)
	pSlotNodeIdx := int32(len(fNodes))
	fNodes = append(fNodes, Node{Op: paramOp, Imm: int64(paramSlot), A: -1, B: -1, C: -1})
	fCmpIdx := int32(len(fNodes))
	fNodes = append(fNodes, Binary(filtCmpOp, valIdx, pSlotNodeIdx))
	fRoot := int(fCmpIdx)
	if origFilt >= 0 {
		fRoot = len(fNodes)
		fNodes = append(fNodes, Binary(OpAnd, origFilt, fCmpIdx))
	}
	filtProg = Program{
		Nodes:      fNodes,
		NumCols:    scoreProg.NumCols,
		FilterNode: fRoot,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkFilterIndices,
		FloatMode:  scoreProg.FloatMode,
	}

	pNodes := make([]Node, len(scoreProg.Nodes), len(scoreProg.Nodes)+extra)
	copy(pNodes, scoreProg.Nodes)
	constIdx = len(pNodes)
	if isF64 {
		pNodes = append(pNodes, Node{Op: OpF64Const, Imm: 0, A: -1, B: -1, C: -1})
	} else {
		pNodes = append(pNodes, ConstI64(0))
	}
	pCmpIdx := int32(len(pNodes))
	pNodes = append(pNodes, Binary(pruneCmpOp, valIdx, int32(constIdx)))
	pRoot := int(pCmpIdx)
	if origFilt >= 0 {
		pRoot = len(pNodes)
		pNodes = append(pNodes, Binary(OpAnd, origFilt, pCmpIdx))
	}
	pruneProg = Program{
		Nodes:      pNodes,
		NumCols:    scoreProg.NumCols,
		FilterNode: pRoot,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
		FloatMode:  scoreProg.FloatMode,
	}
	return filtProg, pruneProg, constIdx, true
}

func sliceNullBitmap(src []uint64, bufSlot **OffHeapUint64Slice, shiftSlot *[]uint64, wordStart, wordsNeeded int, bitOff uint) ([]uint64, error) {
	if len(src) == 0 {
		return nil, nil
	}
	if bitOff == 0 {
		return src[wordStart : wordStart+wordsNeeded], nil
	}
	// Re-align unaligned morsel null bitmap into a pooled off-heap slice.
	buf := *bufSlot
	if buf == nil || buf.Cap() < wordsNeeded {
		nb, err := NewOffHeapUint64Slice(nil, max(wordsNeeded, 64))
		if err != nil {
			return nil, err
		}
		if buf != nil {
			buf.Release()
		}
		*bufSlot = nb
		buf = nb
	}
	if err := buf.SetLen(wordsNeeded); err != nil {
		return nil, err
	}
	dst := buf.Data()
	for w := range wordsNeeded {
		si := wordStart + w
		var v uint64
		if si < len(src) {
			v = src[si] >> bitOff
		}
		if si+1 < len(src) {
			v |= src[si+1] << (64 - bitOff)
		}
		dst[w] = v
	}
	*shiftSlot = dst
	return dst, nil
}

func sliceEvalMorsel(in *EvalInput, mIn *EvalInput, start, mLen, numCols int, sc *topKScratch) error {
	*mIn = *in
	mIn.RowCount = mLen
	mIn.RowBase = 0
	mIn.OutIndices = sc.candIdx[:mLen]
	mIn.ColNoNullMask = in.ColNoNullMask
	end := start + mLen
	wordStart := start >> 6
	bitOff := uint(start & 63)
	wordsNeeded := (mLen + 63) >> 6

	for c := range numCols {
		if len(in.Cols[c]) >= end {
			mIn.Cols[c] = in.Cols[c][start:end]
		}
		if len(in.F64Cols[c]) >= end {
			mIn.F64Cols[c] = in.F64Cols[c][start:end]
		}
		nl, err := sliceNullBitmap(in.ColNulls[c], &sc.nullBuf[c], &sc.shiftNull[c], wordStart, wordsNeeded, bitOff)
		if err != nil {
			return err
		}
		mIn.ColNulls[c] = nl
	}
	for s := range MaxStrViewCols {
		if len(in.StrViewCols[s]) >= end {
			mIn.StrViewCols[s] = in.StrViewCols[s][start:end]
		}
		sn, err := sliceNullBitmap(in.StrViewNulls[s], &sc.strNullBuf[s], &sc.shiftStrNull[s], wordStart, wordsNeeded, bitOff)
		if err != nil {
			return err
		}
		mIn.StrViewNulls[s] = sn
	}
	return nil
}

// topKI64InsertMode maintains an inline binary heap of Top-K int64 scores
// with exact tie-breaking parity with EvalInput.topKI64Insert in interp.go.
// Root 0 always holds the eviction candidate (smallest in DESC, largest in ASC).
// Returns (true, newCutoff) whenever the heap reaches K for the first time or
// root 0's score changes.
func topKI64InsertMode(idxs []int32, scores []int64, k int, count *uint64, rowID int32, score int64, minMode bool) (bool, int64) {
	if k <= 0 {
		return false, 0
	}
	worse := func(i, j int) bool {
		si, sj := scores[i], scores[j]
		if minMode {
			return si > sj || (si == sj && idxs[i] > idxs[j])
		}
		return si < sj || (si == sj && idxs[i] > idxs[j])
	}
	n := int(*count)
	if n < k {
		idxs[n] = rowID
		scores[n] = score
		idx := n
		for idx > 0 {
			parent := (idx - 1) >> 1
			if !worse(idx, parent) {
				break
			}
			idxs[idx], idxs[parent] = idxs[parent], idxs[idx]
			scores[idx], scores[parent] = scores[parent], scores[idx]
			idx = parent
		}
		*count = uint64(n + 1)
		if n+1 == k {
			return true, scores[0]
		}
		return false, 0
	}
	sr := scores[0]
	var better bool
	if minMode {
		better = score < sr || (score == sr && rowID < idxs[0])
	} else {
		better = score > sr || (score == sr && rowID < idxs[0])
	}
	if !better {
		return false, sr
	}
	oldRoot := sr
	idxs[0] = rowID
	scores[0] = score
	idx := 0
	for {
		l := (idx << 1) + 1
		if l >= k {
			break
		}
		best := l
		if r := l + 1; r < k && worse(r, l) {
			best = r
		}
		if !worse(best, idx) {
			break
		}
		idxs[idx], idxs[best] = idxs[best], idxs[idx]
		scores[idx], scores[best] = scores[best], scores[idx]
		idx = best
	}
	newRoot := scores[0]
	return newRoot != oldRoot, newRoot
}

// topKF64InsertMode maintains an inline binary heap of Top-K float64 scores
// (ignoring NaN) with exact tie-breaking on lowest rowID.
// When minMode is false (DESC), heap layout matches EvalInput.topKF64Insert.
// When minMode is true (ASC), root 0 holds the largest retained score.
func topKF64InsertMode(idxs []int32, scores []float64, k int, count *uint64, rowID int32, score float64, minMode bool) (bool, float64) {
	if k <= 0 || math.IsNaN(score) {
		return false, 0
	}
	n := int(*count)
	if n < k {
		idxs[n] = rowID
		scores[n] = score
		i := n
		for i > 0 {
			parent := (i - 1) >> 1
			ps, pi := scores[parent], idxs[parent]
			var isWorse bool
			if minMode {
				isWorse = score > ps || (score == ps && rowID > pi)
			} else {
				isWorse = score < ps || (score == ps && rowID > pi)
			}
			if isWorse {
				scores[i], idxs[i] = ps, pi
				scores[parent], idxs[parent] = score, rowID
				i = parent
			} else {
				break
			}
		}
		*count = uint64(n + 1)
		if n+1 == k {
			return true, scores[0]
		}
		return false, 0
	}
	rootScore := scores[0]
	rootIdx := idxs[0]
	var better bool
	if minMode {
		better = score < rootScore || (score == rootScore && rowID < rootIdx)
	} else {
		better = score > rootScore || (score == rootScore && rowID < rootIdx)
	}
	if !better {
		return false, rootScore
	}
	oldRoot := rootScore
	idxs[0] = rowID
	scores[0] = score
	i := 0
	for {
		left := (i << 1) + 1
		if left >= k {
			break
		}
		worst := left
		ws, wi := scores[left], idxs[left]
		right := left + 1
		if right < k {
			rs, ri := scores[right], idxs[right]
			var rightWorse bool
			if minMode {
				rightWorse = rs > ws || (rs == ws && ri > wi)
			} else {
				rightWorse = rs < ws || (rs == ws && ri > wi)
			}
			if rightWorse {
				worst = right
				ws, wi = rs, ri
			}
		}
		var childWorse bool
		if minMode {
			childWorse = ws > score || (ws == score && wi > rowID)
		} else {
			childWorse = ws < score || (ws == score && wi > rowID)
		}
		if childWorse {
			scores[i], idxs[i] = ws, wi
			scores[worst], idxs[worst] = score, rowID
			i = worst
		} else {
			break
		}
	}
	newRoot := scores[0]
	return newRoot != oldRoot, newRoot
}

func evalSingleRowScore(nodes []Node, valIdx, filtIdx, r int, in *EvalInput, bitsetBits uint64, slotBits *[MaxBitsets]uint64, vals *[MaxOps]int64, nulls *[MaxOps]bool) (score int64, valid bool) {
	wordIdx := r >> 6
	bitMask := uint64(1) << (uint(r) & 63)
	for i := range nodes {
		evalNode(&nodes[i], i, r, wordIdx, bitMask, in, bitsetBits, slotBits, vals, nulls)
	}
	if filtIdx >= 0 && (nulls[filtIdx] || vals[filtIdx] == 0) {
		return 0, false
	}
	if nulls[valIdx] {
		return 0, false
	}
	return vals[valIdx], true
}

func initBitsetBounds(in *EvalInput) (uint64, [MaxBitsets]uint64) {
	bitsetBits := in.BitsetBits
	if bitsetBits == 0 && len(in.Bitset) > 0 {
		bitsetBits = uint64(len(in.Bitset)) * 64
	}
	var slotBits [MaxBitsets]uint64
	for s := range MaxBitsets {
		if in.BitsetSlotsBits[s] > 0 {
			slotBits[s] = in.BitsetSlotsBits[s]
		} else if len(in.Bitsets[s]) > 0 {
			slotBits[s] = uint64(len(in.Bitsets[s])) * 64
		}
	}
	return bitsetBits, slotBits
}

func compactReachableNodes(src []Node, root int) ([]Node, int, bool) {
	if root < 0 || root >= len(src) {
		return nil, -1, false
	}
	var keep [MaxOps]bool
	var stack [MaxOps]int
	sp := 0
	stack[sp] = root
	sp++
	keep[root] = true
	for sp > 0 {
		sp--
		idx := stack[sp]
		n := &src[idx]
		arity := opMeta[n.Op].Arity
		if arity >= 1 && n.A >= 0 && int(n.A) < len(src) && !keep[n.A] {
			keep[n.A] = true
			stack[sp] = int(n.A)
			sp++
		}
		if arity >= 2 && n.B >= 0 && int(n.B) < len(src) && !keep[n.B] {
			keep[n.B] = true
			stack[sp] = int(n.B)
			sp++
		}
		if arity >= 3 && n.C >= 0 && int(n.C) < len(src) && !keep[n.C] {
			keep[n.C] = true
			stack[sp] = int(n.C)
			sp++
		}
	}
	var remap [MaxOps]int32
	for i := range remap {
		remap[i] = -1
	}
	out := make([]Node, 0, len(src))
	for i := range src {
		if !keep[i] {
			continue
		}
		n := src[i]
		arity := opMeta[n.Op].Arity
		if arity >= 1 && n.A >= 0 {
			n.A = remap[n.A]
		}
		if arity >= 2 && n.B >= 0 {
			n.B = remap[n.B]
		}
		if arity >= 3 && n.C >= 0 {
			n.C = remap[n.C]
		}
		remap[i] = int32(len(out))
		out = append(out, n)
	}
	return out, int(remap[root]), true
}

func buildTopKWarmupFiltProg(scoreProg *Program) (Program, bool) {
	wNodes, wRoot, ok := compactReachableNodes(scoreProg.Nodes, scoreProg.FilterNode)
	if !ok {
		return Program{}, false
	}
	return Program{
		Nodes:      wNodes,
		NumCols:    scoreProg.NumCols,
		FilterNode: wRoot,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkFilterIndices,
		FloatMode:  scoreProg.FloatMode,
	}, true
}

func (e *DynamicTopKExecutor) getOrBuildPlan(scoreProg *Program, isF64 bool) (topKSubPlan, error) {
	if err := scoreProg.verify(nil, false); err != nil {
		if _, derr := VerifyIR(scoreProg); derr != nil {
			return topKSubPlan{}, derr
		}
		return topKSubPlan{}, err
	}
	if scoreProg.ValueNode < 0 || scoreProg.ValueNode >= len(scoreProg.Nodes) {
		return topKSubPlan{}, ErrInvalidIR
	}
	key := topKPlanKey{fp: scoreProg.Fingerprint(), isF64: isF64}
	e.planMu.RLock()
	plan, ok := e.plans[key]
	e.planMu.RUnlock()
	if ok {
		return plan, nil
	}

	vpScore, err := VerifyIR(scoreProg)
	if err != nil {
		return topKSubPlan{}, err
	}
	valNodes, valRoot, _ := compactReachableNodes(scoreProg.Nodes, scoreProg.ValueNode)
	plan = topKSubPlan{
		valNode:  scoreProg.Nodes[scoreProg.ValueNode],
		valNodes: valNodes,
		valRoot:  valRoot,
	}
	if scoreProg.FilterNode >= 0 && e.cache != nil {
		if wProg, built := buildTopKWarmupFiltProg(scoreProg); built {
			if wvp, werr := VerifyIR(&wProg); werr == nil {
				plan.warmupFiltVP = wvp
				if cp, cerr := e.cache.Compile(&wProg); cerr == nil {
					cp.Release()
				}
			}
		}
	}
	if paramSlot, hasParamSlot := findFreeParamSlot(vpScore.ParamMask); hasParamSlot && e.cache != nil {
		filtProg, pruneProg, cIdx, built := buildTopKSubProgs(scoreProg, isF64, e.cfg.MinMode, paramSlot)
		if built {
			if fvp, ferr := VerifyIR(&filtProg); ferr == nil {
				if _, perr := VerifyIR(&pruneProg); perr == nil {
					plan.paramSlot = paramSlot
					plan.filtVP = fvp
					plan.pruneProg = pruneProg
					plan.pruneConstIdx = cIdx
					plan.canFilter = true
				}
			}
		}
	}

	e.planMu.Lock()
	e.plans[key] = plan
	e.planMu.Unlock()
	return plan, nil
}

// EvalTopKI64 executes a self-tightening Top-K query for int64 scores.
// Results are returned in inline heap order (matching EvalInterpreted for
// SinkTopKI64); when n == K, outScore[0] == cutoff.
func (e *DynamicTopKExecutor) EvalTopKI64(scoreProg *Program, in *EvalInput, outIdx []int32, outScore []int64) (int, int64, error) {
	if e == nil || scoreProg == nil || in == nil {
		return 0, 0, ErrBounds
	}
	k := e.cfg.K
	if k <= 0 || in.RowCount == 0 {
		return 0, 0, nil
	}
	if in.RowCount < 0 || len(outIdx) < k || len(outScore) < k {
		return 0, 0, ErrBounds
	}

	plan, err := e.getOrBuildPlan(scoreProg, false)
	if err != nil {
		return 0, 0, err
	}

	// Validate column/null/bitset/probe bounds up front using a normalized input copy.
	checkIn := *in
	checkIn.TopK = k
	checkIn.TopKMinMode = e.cfg.MinMode
	checkIn.OutTopKIdx = outIdx[:k]
	checkIn.OutTopKI64Score = outScore[:k]
	if err := scoreProg.CheckBounds(&checkIn); err != nil {
		return 0, 0, err
	}

	morselRows := e.cfg.MorselRows
	sc := e.acquireScratch(morselRows)
	defer e.releaseScratch(sc)

	var pruneVP VerifiedProgram
	if plan.canFilter {
		n := copy(sc.pruneSrc[:], plan.pruneProg.Nodes)
		pruneVP.Program = plan.pruneProg
		pruneVP.Program.Nodes = sc.pruneSrc[:n]
	}

	minMode := e.cfg.MinMode
	idxs := outIdx[:k]
	scores := outScore[:k]
	valIsBareCol := plan.valNode.Op == OpColRef
	valColIdx := int(plan.valNode.Col)
	hasFilter := scoreProg.FilterNode >= 0
	bitsetBits, slotBits := initBitsetBounds(in)

	var count uint64
	var cutoff int64
	var hasCutoff bool
	var morselsTotal, morselsSkipped, rowsScanned, rowsPassed, cutoffUpdates uint64
	var mIn EvalInput
	var vals [MaxOps]int64
	var nulls [MaxOps]bool

	for mStart, mIdx := 0, 0; mStart < in.RowCount; mStart, mIdx = mStart+morselRows, mIdx+1 {
		mLen := min(morselRows, in.RowCount-mStart)
		morselsTotal++

		// ZoneMap pruning via PartialEvalInto once heap is full.
		if hasCutoff && plan.canFilter {
			if zm, ok := e.zoneMapFor(mIdx); ok && len(zm.Cols) > 0 {
				pruneVP.Program.Nodes[plan.pruneConstIdx].Imm = cutoff
				_, status := PartialEvalInto(&pruneVP, zm.Cols, sc.pruneNodes[:0])
				if status == BlockSkip {
					morselsSkipped++
					continue
				}
			}
		}

		rowsScanned += uint64(mLen)
		mRowBase := int32(in.RowBase + mStart)
		if err := sliceEvalMorsel(in, &mIn, mStart, mLen, scoreProg.NumCols, sc); err != nil {
			return 0, 0, err
		}

		// Warmup morsel: fill the heap and tighten the initial cutoff across the
		// full morsel before switching subsequent morsels to SIMD cutoff filtering.
		if !hasCutoff {
			if hasFilter && plan.warmupFiltVP != nil {
				var fRes EvalResult
				if err := e.cache.EvalVerified(plan.warmupFiltVP, &mIn, &fRes); err != nil {
					return 0, 0, err
				}
				cands := mIn.OutIndices[:fRes.Count]
				if valIsBareCol {
					col := mIn.Cols[valColIdx]
					cNull := mIn.ColNulls[valColIdx]
					hasNull := len(cNull) > 0
					for _, ci := range cands {
						idx := int(ci)
						if hasNull && (cNull[idx>>6]&(uint64(1)<<(uint(idx)&63))) != 0 {
							continue
						}
						v := col[idx]
						if hasCutoff {
							if minMode {
								if v > cutoff {
									continue
								}
							} else if v < cutoff {
								continue
							}
						}
						rowsPassed++
						if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), v, minMode); upd {
							cutoff = nc
							hasCutoff = true
							cutoffUpdates++
						}
					}
				} else {
					for _, ci := range cands {
						idx := int(ci)
						s, ok := evalSingleRowScore(plan.valNodes, plan.valRoot, -1, idx, &mIn, bitsetBits, &slotBits, &vals, &nulls)
						if !ok {
							continue
						}
						if hasCutoff {
							if minMode {
								if s > cutoff {
									continue
								}
							} else if s < cutoff {
								continue
							}
						}
						rowsPassed++
						if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), s, minMode); upd {
							cutoff = nc
							hasCutoff = true
							cutoffUpdates++
						}
					}
				}
			} else if !hasFilter && valIsBareCol {
				col := mIn.Cols[valColIdx]
				cNull := mIn.ColNulls[valColIdx]
				hasNull := len(cNull) > 0
				for r := range mLen {
					if hasNull && (cNull[r>>6]&(uint64(1)<<(uint(r)&63))) != 0 {
						continue
					}
					v := col[r]
					if hasCutoff {
						if minMode {
							if v > cutoff {
								continue
							}
						} else if v < cutoff {
							continue
						}
					}
					rowsPassed++
					if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), v, minMode); upd {
						cutoff = nc
						hasCutoff = true
						cutoffUpdates++
					}
				}
			} else {
				for r := range mLen {
					s, ok := evalSingleRowScore(scoreProg.Nodes, scoreProg.ValueNode, scoreProg.FilterNode, r, &mIn, bitsetBits, &slotBits, &vals, &nulls)
					if !ok {
						continue
					}
					if hasCutoff {
						if minMode {
							if s > cutoff {
								continue
							}
						} else if s < cutoff {
							continue
						}
					}
					rowsPassed++
					if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), s, minMode); upd {
						cutoff = nc
						hasCutoff = true
						cutoffUpdates++
					}
				}
			}
			continue
		}

		// Fast path: filter morsel against live $cutoff via cached native kernel.
		if plan.canFilter {
			mIn.ParamsI64[plan.paramSlot] = cutoff
			var fRes EvalResult
			if err := e.cache.EvalVerified(plan.filtVP, &mIn, &fRes); err != nil {
				return 0, 0, err
			}
			cands := mIn.OutIndices[:fRes.Count]
			rowsPassed += fRes.Count
			if valIsBareCol {
				col := mIn.Cols[valColIdx]
				cNull := mIn.ColNulls[valColIdx]
				hasNull := len(cNull) > 0
				for _, ci := range cands {
					idx := int(ci)
					if hasNull && (cNull[idx>>6]&(uint64(1)<<(uint(idx)&63))) != 0 {
						continue
					}
					if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), col[idx], minMode); upd {
						cutoff = nc
						cutoffUpdates++
					}
				}
			} else {
				for _, ci := range cands {
					idx := int(ci)
					s, ok := evalSingleRowScore(plan.valNodes, plan.valRoot, -1, idx, &mIn, bitsetBits, &slotBits, &vals, &nulls)
					if !ok {
						continue
					}
					if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), s, minMode); upd {
						cutoff = nc
						cutoffUpdates++
					}
				}
			}
			continue
		}

		// Fallback when all 16 param slots are used or program exceeds MaxOps.
		if !hasFilter && valIsBareCol {
			col := mIn.Cols[valColIdx]
			cNull := mIn.ColNulls[valColIdx]
			hasNull := len(cNull) > 0
			for r := range mLen {
				if hasNull && (cNull[r>>6]&(uint64(1)<<(uint(r)&63))) != 0 {
					continue
				}
				v := col[r]
				if minMode {
					if v > cutoff {
						continue
					}
				} else if v < cutoff {
					continue
				}
				rowsPassed++
				if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), v, minMode); upd {
					cutoff = nc
					cutoffUpdates++
				}
			}
		} else {
			for r := range mLen {
				s, ok := evalSingleRowScore(scoreProg.Nodes, scoreProg.ValueNode, scoreProg.FilterNode, r, &mIn, bitsetBits, &slotBits, &vals, &nulls)
				if !ok {
					continue
				}
				if minMode {
					if s > cutoff {
						continue
					}
				} else if s < cutoff {
					continue
				}
				rowsPassed++
				if upd, nc := topKI64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), s, minMode); upd {
					cutoff = nc
					cutoffUpdates++
				}
			}
		}
	}

	e.morselsTotal.Add(morselsTotal)
	e.morselsZoneSkipped.Add(morselsSkipped)
	e.rowsScanned.Add(rowsScanned)
	e.rowsPassedCutoff.Add(rowsPassed)
	e.cutoffUpdates.Add(cutoffUpdates)
	if hasCutoff {
		cutoff = scores[0]
	}
	return int(count), cutoff, nil
}

// EvalTopKF64 executes a self-tightening Top-K query for float64 scores.
// NaN scores are ignored and exact ties break deterministically by lowest row
// index. Results are returned in inline heap order (matching EvalInterpreted
// for SinkTopKF64 in DESC mode); when n == K, outScore[0] == cutoff.
func (e *DynamicTopKExecutor) EvalTopKF64(scoreProg *Program, in *EvalInput, outIdx []int32, outScore []float64) (int, float64, error) {
	if e == nil || scoreProg == nil || in == nil {
		return 0, 0, ErrBounds
	}
	k := e.cfg.K
	if k <= 0 || in.RowCount == 0 {
		return 0, 0, nil
	}
	if in.RowCount < 0 || len(outIdx) < k || len(outScore) < k {
		return 0, 0, ErrBounds
	}

	plan, err := e.getOrBuildPlan(scoreProg, true)
	if err != nil {
		return 0, 0, err
	}

	checkIn := *in
	checkIn.TopK = k
	checkIn.TopKMinMode = e.cfg.MinMode
	checkIn.OutTopKIdx = outIdx[:k]
	checkIn.OutTopKScore = outScore[:k]
	if err := scoreProg.CheckBounds(&checkIn); err != nil {
		return 0, 0, err
	}

	morselRows := e.cfg.MorselRows
	sc := e.acquireScratch(morselRows)
	defer e.releaseScratch(sc)

	var pruneVP VerifiedProgram
	if plan.canFilter {
		n := copy(sc.pruneSrc[:], plan.pruneProg.Nodes)
		pruneVP.Program = plan.pruneProg
		pruneVP.Program.Nodes = sc.pruneSrc[:n]
	}

	minMode := e.cfg.MinMode
	idxs := outIdx[:k]
	scores := outScore[:k]
	valIsBareCol := plan.valNode.Op == OpF64ColRef
	valColIdx := int(plan.valNode.Col)
	hasFilter := scoreProg.FilterNode >= 0
	bitsetBits, slotBits := initBitsetBounds(in)

	var count uint64
	var cutoff float64
	var hasCutoff bool
	var morselsTotal, morselsSkipped, rowsScanned, rowsPassed, cutoffUpdates uint64
	var mIn EvalInput
	var vals [MaxOps]int64
	var nulls [MaxOps]bool

	for mStart, mIdx := 0, 0; mStart < in.RowCount; mStart, mIdx = mStart+morselRows, mIdx+1 {
		mLen := min(morselRows, in.RowCount-mStart)
		morselsTotal++

		// ZoneMap pruning via PartialEvalInto once heap is full.
		if hasCutoff && plan.canFilter {
			if zm, ok := e.zoneMapFor(mIdx); ok && len(zm.Cols) > 0 {
				pruneVP.Program.Nodes[plan.pruneConstIdx].Imm = int64(math.Float64bits(cutoff))
				_, status := PartialEvalInto(&pruneVP, zm.Cols, sc.pruneNodes[:0])
				if status == BlockSkip {
					morselsSkipped++
					continue
				}
			}
		}

		rowsScanned += uint64(mLen)
		mRowBase := int32(in.RowBase + mStart)
		if err := sliceEvalMorsel(in, &mIn, mStart, mLen, scoreProg.NumCols, sc); err != nil {
			return 0, 0, err
		}

		// Warmup morsel: fill the heap and tighten the initial cutoff across the
		// full morsel before switching subsequent morsels to SIMD cutoff filtering.
		if !hasCutoff {
			if hasFilter && plan.warmupFiltVP != nil {
				var fRes EvalResult
				if err := e.cache.EvalVerified(plan.warmupFiltVP, &mIn, &fRes); err != nil {
					return 0, 0, err
				}
				cands := mIn.OutIndices[:fRes.Count]
				if valIsBareCol {
					col := mIn.F64Cols[valColIdx]
					cNull := mIn.ColNulls[valColIdx]
					hasNull := len(cNull) > 0
					for _, ci := range cands {
						idx := int(ci)
						if hasNull && (cNull[idx>>6]&(uint64(1)<<(uint(idx)&63))) != 0 {
							continue
						}
						v := col[idx]
						if math.IsNaN(v) {
							continue
						}
						if hasCutoff {
							if minMode {
								if !(v <= cutoff) {
									continue
								}
							} else if !(v >= cutoff) {
								continue
							}
						}
						rowsPassed++
						if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), v, minMode); upd {
							cutoff = nc
							hasCutoff = true
							cutoffUpdates++
						}
					}
				} else {
					for _, ci := range cands {
						idx := int(ci)
						bitsVal, ok := evalSingleRowScore(plan.valNodes, plan.valRoot, -1, idx, &mIn, bitsetBits, &slotBits, &vals, &nulls)
						if !ok {
							continue
						}
						v := math.Float64frombits(uint64(bitsVal))
						if math.IsNaN(v) {
							continue
						}
						if hasCutoff {
							if minMode {
								if !(v <= cutoff) {
									continue
								}
							} else if !(v >= cutoff) {
								continue
							}
						}
						rowsPassed++
						if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), v, minMode); upd {
							cutoff = nc
							hasCutoff = true
							cutoffUpdates++
						}
					}
				}
			} else if !hasFilter && valIsBareCol {
				col := mIn.F64Cols[valColIdx]
				cNull := mIn.ColNulls[valColIdx]
				hasNull := len(cNull) > 0
				for r := range mLen {
					if hasNull && (cNull[r>>6]&(uint64(1)<<(uint(r)&63))) != 0 {
						continue
					}
					v := col[r]
					if math.IsNaN(v) {
						continue
					}
					if hasCutoff {
						if minMode {
							if !(v <= cutoff) {
								continue
							}
						} else if !(v >= cutoff) {
							continue
						}
					}
					rowsPassed++
					if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), v, minMode); upd {
						cutoff = nc
						hasCutoff = true
						cutoffUpdates++
					}
				}
			} else {
				for r := range mLen {
					bitsVal, ok := evalSingleRowScore(scoreProg.Nodes, scoreProg.ValueNode, scoreProg.FilterNode, r, &mIn, bitsetBits, &slotBits, &vals, &nulls)
					if !ok {
						continue
					}
					v := math.Float64frombits(uint64(bitsVal))
					if math.IsNaN(v) {
						continue
					}
					if hasCutoff {
						if minMode {
							if !(v <= cutoff) {
								continue
							}
						} else if !(v >= cutoff) {
							continue
						}
					}
					rowsPassed++
					if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), v, minMode); upd {
						cutoff = nc
						hasCutoff = true
						cutoffUpdates++
					}
				}
			}
			continue
		}

		// Fast path: filter morsel against live $cutoff via cached native kernel.
		if plan.canFilter {
			mIn.ParamsF64[plan.paramSlot] = cutoff
			var fRes EvalResult
			if err := e.cache.EvalVerified(plan.filtVP, &mIn, &fRes); err != nil {
				return 0, 0, err
			}
			cands := mIn.OutIndices[:fRes.Count]
			rowsPassed += fRes.Count
			if valIsBareCol {
				col := mIn.F64Cols[valColIdx]
				cNull := mIn.ColNulls[valColIdx]
				hasNull := len(cNull) > 0
				for _, ci := range cands {
					idx := int(ci)
					if hasNull && (cNull[idx>>6]&(uint64(1)<<(uint(idx)&63))) != 0 {
						continue
					}
					v := col[idx]
					if math.IsNaN(v) {
						continue
					}
					if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), v, minMode); upd {
						cutoff = nc
						cutoffUpdates++
					}
				}
			} else {
				for _, ci := range cands {
					idx := int(ci)
					bitsVal, ok := evalSingleRowScore(plan.valNodes, plan.valRoot, -1, idx, &mIn, bitsetBits, &slotBits, &vals, &nulls)
					if !ok {
						continue
					}
					v := math.Float64frombits(uint64(bitsVal))
					if math.IsNaN(v) {
						continue
					}
					if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(idx), v, minMode); upd {
						cutoff = nc
						cutoffUpdates++
					}
				}
			}
			continue
		}

		// Fallback when all 16 param slots are used or program exceeds MaxOps.
		if !hasFilter && valIsBareCol {
			col := mIn.F64Cols[valColIdx]
			cNull := mIn.ColNulls[valColIdx]
			hasNull := len(cNull) > 0
			for r := range mLen {
				if hasNull && (cNull[r>>6]&(uint64(1)<<(uint(r)&63))) != 0 {
					continue
				}
				v := col[r]
				if math.IsNaN(v) {
					continue
				}
				if minMode {
					if !(v <= cutoff) {
						continue
					}
				} else if !(v >= cutoff) {
					continue
				}
				rowsPassed++
				if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), v, minMode); upd {
					cutoff = nc
					cutoffUpdates++
				}
			}
		} else {
			for r := range mLen {
				bitsVal, ok := evalSingleRowScore(scoreProg.Nodes, scoreProg.ValueNode, scoreProg.FilterNode, r, &mIn, bitsetBits, &slotBits, &vals, &nulls)
				if !ok {
					continue
				}
				v := math.Float64frombits(uint64(bitsVal))
				if math.IsNaN(v) {
					continue
				}
				if minMode {
					if !(v <= cutoff) {
						continue
					}
				} else if !(v >= cutoff) {
					continue
				}
				rowsPassed++
				if upd, nc := topKF64InsertMode(idxs, scores, k, &count, mRowBase+int32(r), v, minMode); upd {
					cutoff = nc
					cutoffUpdates++
				}
			}
		}
	}

	e.morselsTotal.Add(morselsTotal)
	e.morselsZoneSkipped.Add(morselsSkipped)
	e.rowsScanned.Add(rowsScanned)
	e.rowsPassedCutoff.Add(rowsPassed)
	e.cutoffUpdates.Add(cutoffUpdates)
	if hasCutoff {
		cutoff = scores[0]
	}
	return int(count), cutoff, nil
}
