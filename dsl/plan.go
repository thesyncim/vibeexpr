package dsl

import (
	"fmt"
	"strings"
	"sync"

	exprjit "github.com/thesyncim/vibeexpr"
)

const defaultEvalMaxGroups = 1024

var (
	defaultEngineOnce sync.Once
	defaultEngineInst *Engine
)

func getDefaultEngine() *Engine {
	defaultEngineOnce.Do(func() {
		defaultEngineInst = NewEngine(exprjit.DefaultCodeCacheBytes)
	})
	return defaultEngineInst
}

// Engine owns a bounded W^X exprjit.CodeCache used to compile declarative DSL
// queries into immutable, goroutine-safe Plans.
type Engine struct {
	cache *exprjit.CodeCache
}

// NewEngine creates an Engine backed by a CodeCache bounded to maxCodeBytes
// (<= 0 selects exprjit.DefaultCodeCacheBytes).
func NewEngine(maxCodeBytes int) *Engine {
	return &Engine{cache: exprjit.NewCodeCache(maxCodeBytes)}
}

// Cache returns the underlying bounded exprjit.CodeCache.
func (e *Engine) Cache() *exprjit.CodeCache {
	if e == nil {
		return nil
	}
	return e.cache
}

// Close releases all executable code mappings retained by the engine.
func (e *Engine) Close() error {
	if e == nil || e.cache == nil {
		return nil
	}
	return e.cache.Close()
}

// Compile lowers, verifies, and compiles q into an immutable Plan.
func (e *Engine) Compile(q *Query) (*Plan, error) {
	if e == nil || e.cache == nil {
		return nil, fmt.Errorf("dsl: engine is nil or uninitialized")
	}
	cq, err := compileQuery(q)
	if err != nil {
		return nil, err
	}
	cp, err := e.cache.Compile(&cq.prog)
	if err != nil {
		return nil, err
	}
	return &Plan{
		compiled:     cp,
		sink:         cq.prog.Sink,
		colNames:     cq.colNames,
		colTypes:     cq.colTypes,
		numCols:      cq.numCols,
		paramNames:   cq.paramNames,
		paramTypes:   cq.paramTypes,
		numParams:    cq.numParams,
		aggCount:     cq.aggCount,
		valueIsF64:   cq.valueIsF64,
		summary:      cq.summary,
		groupIsHash:  cq.groupIsHash,
		hasGroupCol2: cq.prog.HasGroupCol2,
	}, nil
}

// Plan is an immutable, goroutine-safe compiled query handle.
// All column and parameter names have already been resolved into integer slots;
// zero maps, zero reflection, and zero string lookups occur during execution.
type Plan struct {
	compiled     *exprjit.CompiledProgram
	sink         exprjit.SinkKind
	colNames     [exprjit.MaxCols]string
	colTypes     [exprjit.MaxCols]exprjit.ValueType
	numCols      int
	paramNames   [exprjit.MaxParams]string
	paramTypes   [exprjit.MaxParams]exprjit.ValueType
	numParams    int
	aggCount     int
	valueIsF64   bool
	summary      string
	groupIsHash  bool
	hasGroupCol2 bool
}

// HasGroupCol2 reports whether this Plan groups by two composite int64 columns.
func (p *Plan) HasGroupCol2() bool {
	return p != nil && p.hasGroupCol2
}

// Close releases this Plan's reference to its compiled code mapping.
// Safe to call multiple times or on a nil receiver.
func (p *Plan) Close() {
	if p != nil && p.compiled != nil {
		p.compiled.Release()
	}
}

// Info returns compile-time backend selection and diagnostic metadata.
func (p *Plan) Info() exprjit.CompileInfo {
	if p == nil || p.compiled == nil {
		return exprjit.CompileInfo{}
	}
	return p.compiled.Info()
}

// Explain returns a formatted multi-line diagnostic plan describing the
// compiled DSL query, resolved column/parameter slots, and backend kernel.
func (p *Plan) Explain() string {
	if p == nil {
		return "<nil plan>"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "DSL Plan: %s\n", p.summary)
	if p.numCols > 0 {
		b.WriteString("Columns: [")
		for i := range p.numCols {
			if i > 0 {
				b.WriteString(", ")
			}
			fmt.Fprintf(&b, "%d:%s(%s)", i, p.colNames[i], typeName(p.colTypes[i]))
		}
		b.WriteString("]\n")
	}
	if p.numParams > 0 {
		b.WriteString("Params: [")
		for i := range p.numParams {
			if i > 0 {
				b.WriteString(", ")
			}
			fmt.Fprintf(&b, "%d:%s(%s)", i, p.paramNames[i], typeName(p.paramTypes[i]))
		}
		b.WriteString("]\n")
	}
	if p.compiled != nil {
		b.WriteString(p.compiled.Explain())
	}
	return b.String()
}

// ColumnSlot returns the integer slot assigned to the named column during Compile.
func (p *Plan) ColumnSlot(name string) (int, bool) {
	if p == nil {
		return -1, false
	}
	for i := range p.numCols {
		if p.colNames[i] == name {
			return i, true
		}
	}
	return -1, false
}

// ParamSlot returns the integer slot assigned to the named parameter during Compile.
func (p *Plan) ParamSlot(name string) (int, bool) {
	if p == nil {
		return -1, false
	}
	for i := range p.numParams {
		if p.paramNames[i] == name {
			return i, true
		}
	}
	return -1, false
}

// NumCols returns the number of input columns referenced by this Plan.
func (p *Plan) NumCols() int {
	if p == nil {
		return 0
	}
	return p.numCols
}

// NumParams returns the number of runtime parameters referenced by this Plan.
func (p *Plan) NumParams() int {
	if p == nil {
		return 0
	}
	return p.numParams
}

// Batch holds borrowed integer-slot-indexed columnar buffers and runtime
// parameters for zero-allocation warm execution.
type Batch struct {
	in  exprjit.EvalInput
	err error
}

// NewBatch creates a Batch configured for rowCount rows.
func NewBatch(rowCount int) *Batch {
	return &Batch{in: exprjit.EvalInput{RowCount: rowCount}}
}

// Reset clears bound slices and parameter slots and sets rowCount for reuse.
func (b *Batch) Reset(rowCount int) *Batch {
	b.in = exprjit.EvalInput{RowCount: rowCount}
	b.err = nil
	return b
}

// RowCount returns the configured row count.
func (b *Batch) RowCount() int { return b.in.RowCount }

// SetRowCount updates the batch row count.
func (b *Batch) SetRowCount(n int) *Batch {
	b.in.RowCount = n
	return b
}

// SetInt64 binds a non-nullable int64 column slice at slot and sets its
// ColNoNullMask hint bit.
func (b *Batch) SetInt64(slot int, vals []int64) *Batch {
	if slot < 0 || slot >= exprjit.MaxCols {
		b.err = fmt.Errorf("dsl: int64 column slot %d out of [0,%d)", slot, exprjit.MaxCols)
		return b
	}
	b.in.Cols[slot] = vals
	b.in.ColNulls[slot] = nil
	b.in.ColNoNullMask |= uint32(1) << uint(slot)
	return b
}

// SetInt64Nullable binds an int64 column slice and LSB-first null bitmap
// (bit 1 = NULL) at slot. If nulls is empty, ColNoNullMask is set.
func (b *Batch) SetInt64Nullable(slot int, vals []int64, nulls []uint64) *Batch {
	if slot < 0 || slot >= exprjit.MaxCols {
		b.err = fmt.Errorf("dsl: int64 column slot %d out of [0,%d)", slot, exprjit.MaxCols)
		return b
	}
	b.in.Cols[slot] = vals
	b.in.ColNulls[slot] = nulls
	if len(nulls) == 0 {
		b.in.ColNoNullMask |= uint32(1) << uint(slot)
	} else {
		b.in.ColNoNullMask &^= uint32(1) << uint(slot)
	}
	return b
}

// SetFloat64 binds a non-nullable float64 column slice at slot and sets its
// ColNoNullMask hint bit.
func (b *Batch) SetFloat64(slot int, vals []float64) *Batch {
	if slot < 0 || slot >= exprjit.MaxCols {
		b.err = fmt.Errorf("dsl: float64 column slot %d out of [0,%d)", slot, exprjit.MaxCols)
		return b
	}
	b.in.F64Cols[slot] = vals
	b.in.ColNulls[slot] = nil
	b.in.ColNoNullMask |= uint32(1) << uint(slot)
	return b
}

// SetFloat64Nullable binds a float64 column slice and LSB-first null bitmap
// (bit 1 = NULL) at slot. If nulls is empty, ColNoNullMask is set.
func (b *Batch) SetFloat64Nullable(slot int, vals []float64, nulls []uint64) *Batch {
	if slot < 0 || slot >= exprjit.MaxCols {
		b.err = fmt.Errorf("dsl: float64 column slot %d out of [0,%d)", slot, exprjit.MaxCols)
		return b
	}
	b.in.F64Cols[slot] = vals
	b.in.ColNulls[slot] = nulls
	if len(nulls) == 0 {
		b.in.ColNoNullMask |= uint32(1) << uint(slot)
	} else {
		b.in.ColNoNullMask &^= uint32(1) << uint(slot)
	}
	return b
}

// SetNoNull marks slot as guaranteed NULL-free via exprjit.EvalInput.ColNoNullMask.
func (b *Batch) SetNoNull(slot int) *Batch {
	if slot < 0 || slot >= exprjit.MaxCols {
		b.err = fmt.Errorf("dsl: column slot %d out of [0,%d)", slot, exprjit.MaxCols)
		return b
	}
	b.in.ColNoNullMask |= uint32(1) << uint(slot)
	return b
}

// SetParamI64 sets runtime int64 parameter slot.
func (b *Batch) SetParamI64(slot int, val int64) *Batch {
	if slot < 0 || slot >= exprjit.MaxParams {
		b.err = fmt.Errorf("dsl: int64 param slot %d out of [0,%d)", slot, exprjit.MaxParams)
		return b
	}
	b.in.ParamsI64[slot] = val
	return b
}

// SetParamF64 sets runtime float64 parameter slot.
func (b *Batch) SetParamF64(slot int, val float64) *Batch {
	if slot < 0 || slot >= exprjit.MaxParams {
		b.err = fmt.Errorf("dsl: float64 param slot %d out of [0,%d)", slot, exprjit.MaxParams)
		return b
	}
	b.in.ParamsF64[slot] = val
	return b
}

// Scratch holds reusable per-goroutine working storage wrapping
// exprjit.PipelineScratch (which embeds EvalInput and EvalResult) plus
// preallocated GroupRow output storage for zero-allocation warm EvalInto calls.
type Scratch struct {
	ps               *exprjit.PipelineScratch
	groups           []GroupRow
	hashTouchedValid bool
	hashTouchedLen   int
}

// NewScratch allocates reusable working storage. Passing maxGroups > 0 sizes
// the hash-group tables (rounded up to a power of 2) and GroupRow slice.
func NewScratch(maxGroups int) *Scratch {
	ps := exprjit.NewPipelineScratch(maxGroups, 0)
	s := &Scratch{ps: ps}
	if len(ps.HashKeys) > 0 {
		s.groups = make([]GroupRow, len(ps.HashKeys))
	}
	return s
}

// PipelineScratch returns the underlying exprjit.PipelineScratch.
func (s *Scratch) PipelineScratch() *exprjit.PipelineScratch {
	if s == nil {
		return nil
	}
	return s.ps
}

// GroupRow holds the aggregated values for one hash group key (and optional Key2
// when compiled with GroupBy2).
type GroupRow struct {
	Key    int64
	Key2   int64
	Count  uint64
	Sum    int64
	Min    int64
	Max    int64
	HasVal bool
}

// Result reports scalar, multi-aggregate, or grouped outputs from Eval / EvalInto.
// When returned from EvalInto, Aggs and Groups alias memory owned by Scratch.
type Result struct {
	Count        uint64
	SumI64       int64
	MinI64       int64
	MaxI64       int64
	SumF64       float64
	MinF64       float64
	MaxF64       float64
	HasVal       bool
	HashOverflow bool
	Aggs         []exprjit.AggResult
	Groups       []GroupRow
}

// AvgI64 returns SumI64 / Count and true when Count > 0.
func (r Result) AvgI64() (float64, bool) {
	if r.Count == 0 {
		return 0, false
	}
	return float64(r.SumI64) / float64(r.Count), true
}

// AvgF64 returns SumF64 / Count and true when Count > 0.
func (r Result) AvgF64() (float64, bool) {
	if r.Count == 0 {
		return 0, false
	}
	return r.SumF64 / float64(r.Count), true
}

func applyParamOverrides(in *exprjit.EvalInput, params []ParamBinding) error {
	for i := range params {
		pb := params[i]
		if pb.slot < 0 || pb.slot >= exprjit.MaxParams {
			return fmt.Errorf("dsl: param slot %d out of [0,%d)", pb.slot, exprjit.MaxParams)
		}
		if pb.isF64 {
			in.ParamsF64[pb.slot] = pb.f64
		} else {
			in.ParamsI64[pb.slot] = pb.i64
		}
	}
	return nil
}

// Eval is the convenience execution API taking named Column.Bind / Param.Bind
// values. For zero-allocation hot loops, prefer EvalInto, FilterInto,
// FilterBitmaskInto, ProjectInt64Into, or ProjectFloat64Into.
func (p *Plan) Eval(bindings ...Binding) (Result, error) {
	if p == nil || p.compiled == nil {
		return Result{}, fmt.Errorf("dsl: nil plan")
	}
	var batch Batch
	rowCount := -1
	var seenCols uint32
	for i := range bindings {
		bd := bindings[i]
		if bd.isParam {
			slot, ok := p.ParamSlot(bd.name)
			if !ok {
				continue
			}
			if p.paramTypes[slot] != bd.typ {
				return Result{}, fmt.Errorf("dsl: param %q bound as %s, want %s", bd.name, typeName(bd.typ), typeName(p.paramTypes[slot]))
			}
			if bd.typ == exprjit.TypeFloat64 {
				batch.SetParamF64(slot, bd.pF64)
			} else {
				batch.SetParamI64(slot, bd.pI64)
			}
			continue
		}
		slot, ok := p.ColumnSlot(bd.name)
		if !ok {
			continue
		}
		if p.colTypes[slot] != bd.typ {
			return Result{}, fmt.Errorf("dsl: column %q bound as %s, want %s", bd.name, typeName(bd.typ), typeName(p.colTypes[slot]))
		}
		var n int
		switch bd.typ {
		case exprjit.TypeInt64:
			n = len(bd.i64)
			batch.SetInt64Nullable(slot, bd.i64, bd.nulls)
		case exprjit.TypeFloat64:
			n = len(bd.f64)
			batch.SetFloat64Nullable(slot, bd.f64, bd.nulls)
		case exprjit.TypeBool:
			n = len(bd.bools)
			conv := make([]int64, n)
			for r := range n {
				if bd.bools[r] {
					conv[r] = 1
				}
			}
			batch.SetInt64Nullable(slot, conv, bd.nulls)
		}
		if rowCount == -1 {
			rowCount = n
		} else if n < rowCount {
			rowCount = n
		}
		seenCols |= uint32(1) << uint(slot)
	}
	for i := range p.numCols {
		if seenCols&(uint32(1)<<uint(i)) == 0 {
			return Result{}, fmt.Errorf("dsl: missing binding for column %q", p.colNames[i])
		}
	}
	if rowCount < 0 {
		rowCount = 0
	}
	batch.SetRowCount(rowCount)
	if batch.err != nil {
		return Result{}, batch.err
	}

	maxGroups := 0
	if p.groupIsHash {
		maxGroups = defaultEvalMaxGroups
	}
	for {
		scratch := NewScratch(maxGroups)
		res, err := p.EvalInto(scratch, &batch)
		if err != nil {
			return Result{}, err
		}
		if !res.HashOverflow || maxGroups >= 1<<20 {
			if len(res.Groups) > 0 {
				cp := make([]GroupRow, len(res.Groups))
				copy(cp, res.Groups)
				res.Groups = cp
			}
			if len(res.Aggs) > 0 {
				cp := make([]exprjit.AggResult, len(res.Aggs))
				copy(cp, res.Aggs)
				res.Aggs = cp
			}
			return res, nil
		}
		maxGroups <<= 1
	}
}

// EvalInto executes an aggregate or grouped Plan using caller-owned Scratch and
// slot-indexed Batch buffers. Performs 0 heap allocations on warm calls.
func (p *Plan) EvalInto(scratch *Scratch, batch *Batch, params ...ParamBinding) (Result, error) {
	if p == nil || p.compiled == nil || scratch == nil || scratch.ps == nil || batch == nil {
		return Result{}, exprjit.ErrBounds
	}
	if batch.err != nil {
		return Result{}, batch.err
	}

	ps := scratch.ps
	in := &ps.EvalIn
	*in = batch.in
	if len(params) > 0 {
		if err := applyParamOverrides(in, params); err != nil {
			return Result{}, err
		}
	}

	evRes := &ps.EvalRes
	*evRes = exprjit.EvalResult{}

	isHash := p.sink == exprjit.SinkHashGroupSum || p.sink == exprjit.SinkHashGroupMinMaxSumCount
	if isHash {
		hc := len(ps.HashKeys)
		if hc == 0 || (hc&(hc-1)) != 0 || len(ps.HashSums) < hc || len(ps.HashCounts) < hc {
			return Result{}, exprjit.ErrBounds
		}
		if p.sink == exprjit.SinkHashGroupMinMaxSumCount && (len(ps.HashMins) < hc || len(ps.HashMaxs) < hc) {
			return Result{}, exprjit.ErrBounds
		}
		if scratch.hashTouchedValid && scratch.hashTouchedLen <= len(ps.HashTouched) && scratch.hashTouchedLen*2 < hc {
			for _, slot := range ps.HashTouched[:scratch.hashTouchedLen] {
				ps.HashCounts[slot] = 0
			}
		} else {
			clear(ps.HashCounts[:hc])
		}
		scratch.hashTouchedValid = false
		scratch.hashTouchedLen = 0
		in.HashKeys = ps.HashKeys[:hc]
		if p.hasGroupCol2 {
			if len(ps.HashKeys2) < hc {
				return Result{}, exprjit.ErrBounds
			}
			in.HashKeys2 = ps.HashKeys2[:hc]
		}
		in.HashSums = ps.HashSums[:hc]
		in.HashCounts = ps.HashCounts[:hc]
		if p.sink == exprjit.SinkHashGroupMinMaxSumCount {
			in.HashMins = ps.HashMins[:hc]
			in.HashMaxs = ps.HashMaxs[:hc]
		}
		if len(ps.HashTouched) >= hc {
			in.HashTouched = ps.HashTouched[:hc]
		} else if len(ps.HashTouched) > 0 {
			in.HashTouched = ps.HashTouched
		}
	}

	if in.RowCount == 0 {
		if p.sink == exprjit.SinkMultiAgg {
			return Result{Aggs: evRes.AggResults[:p.aggCount]}, nil
		}
		return Result{}, nil
	}

	if err := p.compiled.Eval(in, evRes); err != nil {
		return Result{}, err
	}

	res := Result{
		Count:        evRes.Count,
		HashOverflow: evRes.HashOverflow,
	}

	switch p.sink {
	case exprjit.SinkSumI64:
		res.SumI64 = evRes.Sum
		res.HasVal = evRes.Count > 0
	case exprjit.SinkMinMaxSumCount:
		res.SumI64 = evRes.Sum
		res.MinI64 = evRes.Min
		res.MaxI64 = evRes.Max
		res.HasVal = evRes.HasMin
	case exprjit.SinkSumF64:
		res.SumF64 = evRes.SumF64
		res.HasVal = evRes.Count > 0
	case exprjit.SinkMinMaxSumCountF64:
		res.SumF64 = evRes.SumF64
		res.MinF64 = evRes.MinF64
		res.MaxF64 = evRes.MaxF64
		res.HasVal = evRes.HasMin
	case exprjit.SinkMultiAgg:
		res.Aggs = evRes.AggResults[:p.aggCount]
	case exprjit.SinkHashGroupSum, exprjit.SinkHashGroupMinMaxSumCount:
		hasTouched := !evRes.HashOverflow && int(evRes.HashTouchedLen) <= len(in.HashTouched)
		if hasTouched {
			scratch.hashTouchedValid = true
			scratch.hashTouchedLen = int(evRes.HashTouchedLen)
		}
		if len(scratch.groups) < int(evRes.HashGroups) {
			scratch.groups = make([]GroupRow, evRes.HashGroups)
		}
		gn := 0
		isMM := p.sink == exprjit.SinkHashGroupMinMaxSumCount
		if hasTouched {
			for _, slot := range in.HashTouched[:evRes.HashTouchedLen] {
				cnt := ps.HashCounts[slot]
				if cnt == 0 {
					continue
				}
				gr := GroupRow{
					Key:    ps.HashKeys[slot],
					Count:  cnt,
					Sum:    ps.HashSums[slot],
					HasVal: true,
				}
				if p.hasGroupCol2 {
					gr.Key2 = ps.HashKeys2[slot]
				}
				if isMM {
					gr.Min = ps.HashMins[slot]
					gr.Max = ps.HashMaxs[slot]
				}
				scratch.groups[gn] = gr
				gn++
			}
		} else {
			for slot := range in.HashKeys {
				cnt := ps.HashCounts[slot]
				if cnt == 0 {
					continue
				}
				gr := GroupRow{
					Key:    ps.HashKeys[slot],
					Count:  cnt,
					Sum:    ps.HashSums[slot],
					HasVal: true,
				}
				if p.hasGroupCol2 {
					gr.Key2 = ps.HashKeys2[slot]
				}
				if isMM {
					gr.Min = ps.HashMins[slot]
					gr.Max = ps.HashMaxs[slot]
				}
				if gn >= len(scratch.groups) {
					scratch.groups = append(scratch.groups, gr)
				} else {
					scratch.groups[gn] = gr
				}
				gn++
			}
		}
		res.Groups = scratch.groups[:gn]
	}

	return res, nil
}

// FilterInto writes passing row indices into indices and returns the count written.
// Safe for concurrent calls on the same immutable Plan; performs 0 heap allocations.
func (p *Plan) FilterInto(indices []uint32, batch *Batch, params ...ParamBinding) (int, error) {
	if p == nil || p.compiled == nil || batch == nil {
		return 0, exprjit.ErrBounds
	}
	if p.sink != exprjit.SinkFilterIndices {
		return 0, fmt.Errorf("dsl: FilterInto requires a filter-indices plan, got sink %d", p.sink)
	}
	if batch.err != nil {
		return 0, batch.err
	}
	in := batch.in
	if len(params) > 0 {
		if err := applyParamOverrides(&in, params); err != nil {
			return 0, err
		}
	}
	in.OutIndices = indices
	var res exprjit.EvalResult
	if err := p.compiled.Eval(&in, &res); err != nil {
		return 0, err
	}
	return int(res.Count), nil
}

// FilterBitmaskInto writes passing rows as an LSB-first packed bitmask into bitmask
// and returns the number of passing rows.
// Safe for concurrent calls on the same immutable Plan; performs 0 heap allocations.
func (p *Plan) FilterBitmaskInto(bitmask []uint64, batch *Batch, params ...ParamBinding) (int, error) {
	if p == nil || p.compiled == nil || batch == nil {
		return 0, exprjit.ErrBounds
	}
	if p.sink != exprjit.SinkFilterBitmask {
		return 0, fmt.Errorf("dsl: FilterBitmaskInto requires a FilterBitmask plan, got sink %d", p.sink)
	}
	if batch.err != nil {
		return 0, batch.err
	}
	in := batch.in
	if len(params) > 0 {
		if err := applyParamOverrides(&in, params); err != nil {
			return 0, err
		}
	}
	in.OutBitmask = bitmask
	var res exprjit.EvalResult
	if err := p.compiled.Eval(&in, &res); err != nil {
		return 0, err
	}
	return int(res.Count), nil
}

// ProjectInt64Into evaluates an int64 projection into out (and optional LSB-first
// null bitmap outNulls) and returns the number of non-NULL projected rows.
// Safe for concurrent calls on the same immutable Plan; performs 0 heap allocations.
func (p *Plan) ProjectInt64Into(out []int64, outNulls []uint64, batch *Batch, params ...ParamBinding) (int, error) {
	if p == nil || p.compiled == nil || batch == nil {
		return 0, exprjit.ErrBounds
	}
	if p.sink != exprjit.SinkProjectI64 {
		return 0, fmt.Errorf("dsl: ProjectInt64Into requires a ProjectI64 plan, got sink %d", p.sink)
	}
	if batch.err != nil {
		return 0, batch.err
	}
	in := batch.in
	if len(params) > 0 {
		if err := applyParamOverrides(&in, params); err != nil {
			return 0, err
		}
	}
	in.OutI64 = out
	in.OutNulls = outNulls
	var res exprjit.EvalResult
	if err := p.compiled.Eval(&in, &res); err != nil {
		return 0, err
	}
	return int(res.Count), nil
}

// ProjectFloat64Into evaluates a float64 projection into out (and optional LSB-first
// null bitmap outNulls) and returns the number of non-NULL projected rows.
// Safe for concurrent calls on the same immutable Plan; performs 0 heap allocations.
func (p *Plan) ProjectFloat64Into(out []float64, outNulls []uint64, batch *Batch, params ...ParamBinding) (int, error) {
	if p == nil || p.compiled == nil || batch == nil {
		return 0, exprjit.ErrBounds
	}
	if p.sink != exprjit.SinkProjectF64 {
		return 0, fmt.Errorf("dsl: ProjectFloat64Into requires a ProjectF64 plan, got sink %d", p.sink)
	}
	if batch.err != nil {
		return 0, batch.err
	}
	in := batch.in
	if len(params) > 0 {
		if err := applyParamOverrides(&in, params); err != nil {
			return 0, err
		}
	}
	in.OutF64 = out
	in.OutNulls = outNulls
	var res exprjit.EvalResult
	if err := p.compiled.Eval(&in, &res); err != nil {
		return 0, err
	}
	return int(res.Count), nil
}
