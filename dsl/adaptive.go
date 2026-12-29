package dsl

import (
	"fmt"

	exprjit "github.com/thesyncim/vibeexpr"
)

// SetOffHeapInt64 binds a non-nullable off-heap int64 column at slot and sets
// its ColNoNullMask hint bit. The slice must remain live and unreleased for the
// duration of evaluation.
func (b *Batch) SetOffHeapInt64(slot int, col *exprjit.OffHeapInt64Slice) *Batch {
	if col == nil {
		b.err = fmt.Errorf("dsl: nil OffHeapInt64Slice for slot %d", slot)
		return b
	}
	return b.SetInt64(slot, col.Data())
}

// SetOffHeapInt64Nullable binds an off-heap int64 column and optional off-heap
// LSB-first null bitmap (bit 1 = NULL) at slot.
func (b *Batch) SetOffHeapInt64Nullable(slot int, col *exprjit.OffHeapInt64Slice, nulls *exprjit.OffHeapUint64Slice) *Batch {
	if col == nil {
		b.err = fmt.Errorf("dsl: nil OffHeapInt64Slice for slot %d", slot)
		return b
	}
	var nullData []uint64
	if nulls != nil {
		nullData = nulls.Data()
	}
	return b.SetInt64Nullable(slot, col.Data(), nullData)
}

// SetOffHeapFloat64 binds a non-nullable off-heap float64 column at slot and
// sets its ColNoNullMask hint bit.
func (b *Batch) SetOffHeapFloat64(slot int, col *exprjit.OffHeapFloat64Slice) *Batch {
	if col == nil {
		b.err = fmt.Errorf("dsl: nil OffHeapFloat64Slice for slot %d", slot)
		return b
	}
	return b.SetFloat64(slot, col.Data())
}

// SetOffHeapFloat64Nullable binds an off-heap float64 column and optional
// off-heap LSB-first null bitmap (bit 1 = NULL) at slot.
func (b *Batch) SetOffHeapFloat64Nullable(slot int, col *exprjit.OffHeapFloat64Slice, nulls *exprjit.OffHeapUint64Slice) *Batch {
	if col == nil {
		b.err = fmt.Errorf("dsl: nil OffHeapFloat64Slice for slot %d", slot)
		return b
	}
	var nullData []uint64
	if nulls != nil {
		nullData = nulls.Data()
	}
	return b.SetFloat64Nullable(slot, col.Data(), nullData)
}

// SetOffHeapNulls binds an off-heap LSB-first null bitmap (bit 1 = NULL) at
// slot. Passing nil clears the null bitmap and sets ColNoNullMask.
func (b *Batch) SetOffHeapNulls(slot int, nulls *exprjit.OffHeapUint64Slice) *Batch {
	if slot < 0 || slot >= exprjit.MaxCols {
		b.err = fmt.Errorf("dsl: null bitmap column slot %d out of [0,%d)", slot, exprjit.MaxCols)
		return b
	}
	if nulls == nil || nulls.Len() == 0 {
		b.in.ColNulls[slot] = nil
		b.in.ColNoNullMask |= uint32(1) << uint(slot)
		return b
	}
	b.in.ColNulls[slot] = nulls.Data()
	b.in.ColNoNullMask &^= uint32(1) << uint(slot)
	return b
}

// SetOffHeapBitset binds an off-heap uint64 bitset for OpInBitset membership tests.
func (b *Batch) SetOffHeapBitset(bitset *exprjit.OffHeapUint64Slice) *Batch {
	if bitset == nil {
		b.in.Bitset = nil
		b.in.BitsetBits = 0
		return b
	}
	d := bitset.Data()
	b.in.Bitset = d
	b.in.BitsetBits = uint64(len(d)) * 64
	return b
}

// SetOffHeapBitsetSlot binds an off-heap uint64 bitset at slot.
func (b *Batch) SetOffHeapBitsetSlot(slot int, bitset *exprjit.OffHeapUint64Slice) *Batch {
	if slot < 0 || slot >= exprjit.MaxBitsets {
		b.err = fmt.Errorf("dsl: bitset slot %d out of [0,%d)", slot, exprjit.MaxBitsets)
		return b
	}
	if bitset == nil {
		b.in.Bitsets[slot] = nil
		b.in.BitsetSlotsBits[slot] = 0
		return b
	}
	d := bitset.Data()
	b.in.Bitsets[slot] = d
	b.in.BitsetSlotsBits[slot] = uint64(len(d)) * 64
	return b
}

// SetOffHeapHashTable binds a power-of-2 OffHeapHashTable to the batch's hash
// output arrays.
func (b *Batch) SetOffHeapHashTable(ht *exprjit.OffHeapHashTable) *Batch {
	if ht == nil {
		b.err = fmt.Errorf("dsl: nil OffHeapHashTable")
		return b
	}
	hc := ht.Cap()
	if hc <= 0 || (hc&(hc-1)) != 0 {
		b.err = fmt.Errorf("dsl: OffHeapHashTable capacity %d is not a positive power of 2", hc)
		return b
	}
	b.in.HashKeys = ht.Keys
	b.in.HashKeys2 = ht.Keys2
	b.in.HashSums = ht.Sums
	b.in.HashCounts = ht.Counts
	b.in.HashMins = ht.Mins
	b.in.HashMaxs = ht.Maxs
	b.in.HashTouched = ht.Touched
	nAggs := ht.MaxAggs()
	for i := range nAggs {
		b.in.HashAggVals[i] = ht.AggVals[i]
		b.in.HashAggCounts[i] = ht.AggCounts[i]
	}
	for i := nAggs; i < exprjit.MaxAggs; i++ {
		b.in.HashAggVals[i] = nil
		b.in.HashAggCounts[i] = nil
	}
	return b
}

// BindOffHeapInt64 binds a non-nullable OffHeapInt64Slice to col for Plan.Eval.
func BindOffHeapInt64(col Column[int64], vals *exprjit.OffHeapInt64Slice) Binding {
	if vals == nil {
		return col.Bind(nil)
	}
	return col.Bind(vals.Data())
}

// BindOffHeapInt64Nullable binds an OffHeapInt64Slice and optional off-heap
// LSB-first null bitmap to col for Plan.Eval.
func BindOffHeapInt64Nullable(col Column[int64], vals *exprjit.OffHeapInt64Slice, nulls *exprjit.OffHeapUint64Slice) Binding {
	var data []int64
	if vals != nil {
		data = vals.Data()
	}
	var nullData []uint64
	if nulls != nil {
		nullData = nulls.Data()
	}
	return col.BindNullable(data, nullData)
}

// BindOffHeapFloat64 binds a non-nullable OffHeapFloat64Slice to col for Plan.Eval.
func BindOffHeapFloat64(col Column[float64], vals *exprjit.OffHeapFloat64Slice) Binding {
	if vals == nil {
		return col.Bind(nil)
	}
	return col.Bind(vals.Data())
}

// BindOffHeapFloat64Nullable binds an OffHeapFloat64Slice and optional off-heap
// LSB-first null bitmap to col for Plan.Eval.
func BindOffHeapFloat64Nullable(col Column[float64], vals *exprjit.OffHeapFloat64Slice, nulls *exprjit.OffHeapUint64Slice) Binding {
	var data []float64
	if vals != nil {
		data = vals.Data()
	}
	var nullData []uint64
	if nulls != nil {
		nullData = nulls.Data()
	}
	return col.BindNullable(data, nullData)
}

// EvalIntoOffHeapTable executes a hash-grouped Plan directly into an off-heap
// OffHeapHashTable with zero heap allocations on warm calls. It returns the
// aggregate Result and the touched slot count suitable for ht.ClearTouched.
// Callers must call ht.ClearTouched(touched) or ht.ClearAll() before reusing ht
// for an independent evaluation.
func (p *Plan) EvalIntoOffHeapTable(ht *exprjit.OffHeapHashTable, batch *Batch, params ...ParamBinding) (Result, uint64, error) {
	if p == nil || p.compiled == nil || ht == nil || batch == nil {
		return Result{}, 0, exprjit.ErrBounds
	}
	if batch.err != nil {
		return Result{}, 0, batch.err
	}
	isHash := p.sink == exprjit.SinkHashGroupSum ||
		p.sink == exprjit.SinkHashGroupMinMaxSumCount ||
		p.sink == exprjit.SinkHashGroupMultiAgg
	if !isHash {
		return Result{}, 0, fmt.Errorf("dsl: EvalIntoOffHeapTable requires a hash-grouped plan, got sink %d", p.sink)
	}
	hc := ht.Cap()
	if hc <= 0 || (hc&(hc-1)) != 0 || len(ht.Keys) < hc || len(ht.Sums) < hc || len(ht.Counts) < hc {
		return Result{}, 0, exprjit.ErrBounds
	}
	if p.hasGroupCol2 && len(ht.Keys2) < hc {
		return Result{}, 0, exprjit.ErrBounds
	}
	if p.sink == exprjit.SinkHashGroupMinMaxSumCount && (len(ht.Mins) < hc || len(ht.Maxs) < hc) {
		return Result{}, 0, exprjit.ErrBounds
	}
	if p.sink == exprjit.SinkHashGroupMultiAgg {
		if ht.MaxAggs() < p.aggCount {
			return Result{}, 0, exprjit.ErrBounds
		}
		for i := range p.aggCount {
			if len(ht.AggVals[i]) < hc || len(ht.AggCounts[i]) < hc {
				return Result{}, 0, exprjit.ErrBounds
			}
		}
	}

	in := batch.in
	if len(params) > 0 {
		if err := applyParamOverrides(&in, params); err != nil {
			return Result{}, 0, err
		}
	}
	in.HashKeys = ht.Keys[:hc]
	if p.hasGroupCol2 {
		in.HashKeys2 = ht.Keys2[:hc]
	}
	in.HashSums = ht.Sums[:hc]
	in.HashCounts = ht.Counts[:hc]
	if p.sink == exprjit.SinkHashGroupMinMaxSumCount {
		in.HashMins = ht.Mins[:hc]
		in.HashMaxs = ht.Maxs[:hc]
	}
	if len(ht.Touched) >= hc {
		in.HashTouched = ht.Touched[:hc]
	} else if len(ht.Touched) > 0 {
		in.HashTouched = ht.Touched
	}
	if p.sink == exprjit.SinkHashGroupMultiAgg {
		for i := range p.aggCount {
			in.HashAggVals[i] = ht.AggVals[i][:hc]
			in.HashAggCounts[i] = ht.AggCounts[i][:hc]
		}
	}

	if in.RowCount == 0 {
		return Result{}, 0, nil
	}

	var evRes exprjit.EvalResult
	if err := p.compiled.Eval(&in, &evRes); err != nil {
		return Result{}, 0, err
	}
	return Result{
		Count:        evRes.Count,
		HashOverflow: evRes.HashOverflow,
	}, evRes.HashTouchedLen, nil
}
