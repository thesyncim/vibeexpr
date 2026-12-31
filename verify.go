package exprjit

import (
	"fmt"
	"math/bits"
)

// VerifiedProgram holds a statically verified IR program and inferred node types.
type VerifiedProgram struct {
	Program            Program
	Types              []ValueType
	UsedCol            uint32         // bitmask of referenced columns
	F64ColMask         uint32         // bitmask of float64 columns referenced by OpF64ColRef
	CompressedColMask  uint32         // bitmask of compressed columns referenced by OpColRefBitPacked/ZigZagW/FOR/ALP
	CompressedColWidth [MaxCols]uint8 // bit width (2, 4, 8, 16, or 32) for each bit set in CompressedColMask
	ALPColMask         uint32         // bitmask of ALP float64 columns referenced by OpColRefALP
	UsesF64            bool
	UsesBitset         bool
	UsesProbe          bool
	UsesProbeVals      bool
	ProbeSlotMask      uint8  // bit s = 1 iff OpHashProbeSlot* references slot s
	ProbeSlotValMask   uint8  // bit s = 1 iff OpHashProbeSlotI64 references slot s
	BloomSlotMask      uint8  // bit s = 1 iff OpBloomProbe references slot s
	BitsetSlotMask     uint8  // bit s = 1 iff OpBitsetSlot references slot s
	FSSTColMask        uint8  // bit s = 1 iff OpColRefFSST* references slot s
	JSONBColMask       uint8  // bit s = 1 iff OpJSONBGet* references slot s
	RLEColMask         uint8  // bit s = 1 iff OpColRefRLE references slot s
	ByteSliceColMask   uint8  // bit s = 1 iff OpColRefByteSlice references slot s
	UsesStrView        bool   // true iff any OpStrView16Cmp or OpStrViewHashProbe node is present
	StrViewColMask     uint8  // bit s = 1 iff OpStrView* references column slot s
	StrViewTargetMask  uint8  // bit t = 1 iff OpStrView16Cmp references target slot t
	StrProbeSlotMask   uint8  // bit s = 1 iff OpStrViewHashProbe references probe table slot s
	ParamMask          uint16 // bit s = 1 iff OpParamI64 or OpParamF64 references slot s
	F64ParamMask       uint16 // bit s = 1 iff OpParamF64 references slot s
	ParamCount         int    // popcount(ParamMask)
	FP                 uint64
}

// CheckBounds validates caller-owned slices in O(1) using precomputed
// verification metadata instead of rescanning Program.Nodes.
func (vp *VerifiedProgram) CheckBounds(in *EvalInput) error {
	if vp == nil || in == nil {
		return ErrBounds
	}
	if in.RowCount < 0 {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	return vp.Program.checkBoundsWithMetaV4(in, vp.UsedCol, vp.F64ColMask, vp.CompressedColMask, vp.ALPColMask, vp.CompressedColWidth, vp.UsesBitset, vp.BitsetSlotMask, vp.UsesProbe, vp.UsesProbeVals, vp.ProbeSlotMask, vp.ProbeSlotValMask, vp.BloomSlotMask, vp.StrViewColMask, vp.StrProbeSlotMask)
}

// VerifyIR performs static eBPF-style validation on p driven directly by the
// declarative opMeta and sinkMeta tables: strict topological DAG ordering
// (src < dst), bounds on ops/cols/groups, static type checking across all
// operands and sink roots, and zero drift from metadata definitions.
func VerifyIR(p *Program) (*VerifiedProgram, error) {
	s := AcquireCompileScratch()
	defer ReleaseCompileScratch(s)
	var vp VerifiedProgram
	if err := p.verifyOpts(&vp, true, true, &s.Types); err != nil {
		return nil, err
	}
	vp.Program = p.clone()
	vp.FP = vp.Program.Fingerprint()
	return &vp, nil
}

// verifyCold validates p with full error diagnostics while skipping allocation
// of the unused VerifiedProgram.Types slice on cold JIT compilation paths.
func verifyCold(p *Program) (*VerifiedProgram, error) {
	s := AcquireCompileScratch()
	defer ReleaseCompileScratch(s)
	var vp VerifiedProgram
	if err := p.verifyOpts(&vp, true, false, &s.Types); err != nil {
		return nil, err
	}
	vp.Program = p.clone()
	vp.FP = vp.Program.Fingerprint()
	return &vp, nil
}

func (p *Program) clone() Program {
	// Copy only the scalar fields. Assigning *p first would make the
	// optimizer's temporary node array escape even after replacing Nodes.
	out := Program{
		Nodes:        make([]Node, len(p.Nodes)),
		NumCols:      p.NumCols,
		FilterNode:   p.FilterNode,
		ValueNode:    p.ValueNode,
		GroupCol:     p.GroupCol,
		GroupCol2:    p.GroupCol2,
		HasGroupCol2: p.HasGroupCol2,
		MaxGroups:    p.MaxGroups,
		Sink:         p.Sink,
		FloatMode:    p.FloatMode,
	}
	copy(out.Nodes, p.Nodes)
	if len(p.Aggs) > 0 {
		out.Aggs = make([]AggSpec, len(p.Aggs))
		copy(out.Aggs, p.Aggs)
	}
	if p.ColRangeMask != 0 && len(p.ColRanges) > 0 {
		out.ColRangeMask = p.ColRangeMask
		out.ColRanges = make([]ColRange, len(p.ColRanges))
		copy(out.ColRanges, p.ColRanges)
	}
	return out
}

// verify is the shared validation pass for owned programs and wire frames.
// With a nil destination it validates only. Wire calls skip retained types
// and formatting diagnostics so even malformed frames need no allocation.
func (p *Program) verify(vp *VerifiedProgram, detailed bool) error {
	var types [MaxOps]ValueType
	return p.verifyOpts(vp, detailed, detailed, &types)
}

func (p *Program) verifyOpts(vp *VerifiedProgram, detailed, keepTypes bool, types *[MaxOps]ValueType) error {
	if p == nil {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: nil program", ErrInvalidIR)
	}
	if p.NumCols < 0 || p.NumCols > MaxCols {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: NumCols %d out of [0,%d]", ErrInvalidIR, p.NumCols, MaxCols)
	}
	if len(p.Nodes) == 0 || len(p.Nodes) > MaxOps {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: node count %d out of [1,%d]", ErrInvalidIR, len(p.Nodes), MaxOps)
	}
	sm, ok := LookupSinkMeta(p.Sink)
	if !ok {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: invalid sink %d", ErrInvalidIR, p.Sink)
	}
	if p.FloatMode > FloatReproducible {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: invalid float mode %d", ErrInvalidIR, p.FloatMode)
	}

	var usedCols uint32
	var f64Cols uint32
	var compCols uint32
	var alpCols uint32
	var compWidths [MaxCols]uint8
	usesF64 := sm.NeedsF64
	usesBitset := false
	usesProbe := false
	usesProbeVals := false
	var probeSlotMask uint8
	var probeSlotValMask uint8
	var bloomSlotMask uint8
	var fsstColMask, jsonbColMask, rleColMask, byteSliceColMask uint8
	usesStrView := false
	var strViewColMask, strViewTargetMask, strProbeSlotMask uint8
	var bitsetSlotMask uint8
	var paramMask uint16
	var f64ParamMask uint16
	validRef := func(idx, limit int, want ValueType) bool {
		return idx >= 0 && idx < limit && (want == TypeInvalid || types[idx] == want)
	}
	badRef := func(idx, limit int, want ValueType) error {
		if !detailed {
			return ErrInvalidIR
		}
		if idx < 0 || idx >= limit {
			return fmt.Errorf("%w: operand %d violates DAG order at node %d", ErrInvalidIR, idx, limit)
		}
		return fmt.Errorf("%w: node %d operand %d has type %d, want %d", ErrInvalidIR, limit, idx, types[idx], want)
	}

	for i := range p.Nodes {
		n := &p.Nodes[i]
		m, ok := LookupOpMeta(n.Op)
		if !ok {
			if !detailed {
				return ErrInvalidIR
			}
			return fmt.Errorf("%w: node %d invalid op %d", ErrInvalidIR, i, n.Op)
		}
		if m.FPEligible {
			usesF64 = true
		}

		// Generic metadata-driven arity & operand type validation.
		args := [3]int32{n.A, n.B, n.C}
		for a := range int(m.Arity) {
			if !validRef(int(args[a]), i, m.ArgTypes[a]) {
				return badRef(int(args[a]), i, m.ArgTypes[a])
			}
		}

		// Special per-op constraints that cannot be expressed as a fixed triple.
		switch n.Op {
		case OpColRef, OpF64ColRef:
			if int(n.Col) >= p.NumCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d Col %d >= NumCols %d", ErrInvalidIR, i, n.Col, p.NumCols)
			}
			mask := uint32(1) << uint(n.Col)
			isF64 := n.Op == OpF64ColRef
			if usedCols&mask != 0 && ((f64Cols&mask != 0) != isF64 || (compCols&mask != 0)) {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d column %d used with conflicting storage kind", ErrInvalidIR, i, n.Col)
			}
			usedCols |= mask
			if isF64 {
				f64Cols |= mask
			}
		case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR, OpColRefALP:
			if int(n.Col) >= p.NumCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d Col %d >= NumCols %d", ErrInvalidIR, i, n.Col, p.NumCols)
			}
			if !isValidPackedWidth(n.Mask) {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d invalid packed width %d (want 2,4,8,16,32)", ErrInvalidIR, i, n.Mask)
			}
			mask := uint32(1) << uint(n.Col)
			isALP := n.Op == OpColRefALP
			if usedCols&mask != 0 && ((compCols&mask == 0) || compWidths[n.Col] != uint8(n.Mask) || (alpCols&mask != 0) != isALP) {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d column %d used with conflicting storage kind or width", ErrInvalidIR, i, n.Col)
			}
			usedCols |= mask
			compCols |= mask
			compWidths[n.Col] = uint8(n.Mask)
			if isALP {
				alpCols |= mask
			}
		case OpHashProbeExists:
			usesProbe = true
		case OpHashProbeI64:
			usesProbe = true
			usesProbeVals = true
		case OpHashProbeSlotExists, OpHashProbeSlotI64:
			if n.Imm < 0 || n.Imm >= MaxProbeTables {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d probe slot %d out of [0,%d)", ErrInvalidIR, i, n.Imm, MaxProbeTables)
			}
			probeSlotMask |= 1 << uint8(n.Imm)
			if n.Op == OpHashProbeSlotI64 {
				probeSlotValMask |= 1 << uint8(n.Imm)
			}
		case OpBloomProbe:
			if n.Imm < 0 || n.Imm >= MaxBlooms {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d bloom slot %d out of [0,%d)", ErrInvalidIR, i, n.Imm, MaxBlooms)
			}
			bloomSlotMask |= 1 << uint8(n.Imm)
		case OpColRefFSSTEq, OpColRefFSSTPrefix:
			if int(n.Col) >= MaxFSSTCols || n.Imm < 0 || n.Imm >= MaxFSSTCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d FSST slot/pattern out of [0,%d)", ErrInvalidIR, i, MaxFSSTCols)
			}
			fsstColMask |= 1 << n.Col
		case OpJSONBGetI64, OpJSONBGetF64, OpJSONBHasKey, OpJSONBTypeOf, OpJSONBGetBool:
			if int(n.Col) >= MaxJSONBCols || n.Imm < 0 || n.Imm >= MaxJSONBCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d JSONB slot/key out of [0,%d)", ErrInvalidIR, i, MaxJSONBCols)
			}
			jsonbColMask |= 1 << n.Col
		case OpJSONBStrEq, OpJSONBStrPrefix:
			if int(n.Col) >= MaxJSONBCols || n.Imm < 0 || n.Imm >= MaxJSONBCols || n.Mask >= MaxJSONBCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d JSONB slot/key/target out of [0,%d)", ErrInvalidIR, i, MaxJSONBCols)
			}
			jsonbColMask |= 1 << n.Col
		case OpColRefRLE:
			if int(n.Col) >= MaxRLECols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d RLE slot %d out of [0,%d)", ErrInvalidIR, i, n.Col, MaxRLECols)
			}
			rleColMask |= 1 << n.Col
		case OpColRefByteSlice:
			if int(n.Col) >= MaxByteSliceCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d ByteSlice slot %d out of [0,%d)", ErrInvalidIR, i, n.Col, MaxByteSliceCols)
			}
			byteSliceColMask |= 1 << n.Col
		case OpStrView16Cmp:
			if int(n.Col) >= MaxStrViewCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d StrView16 col slot %d out of [0,%d)", ErrInvalidIR, i, n.Col, MaxStrViewCols)
			}
			if n.Imm < 0 || n.Imm >= MaxStrViewCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d StrView16 target slot %d out of [0,%d)", ErrInvalidIR, i, n.Imm, MaxStrViewCols)
			}
			op := StrView16Op(n.Mask)
			if op < StrOpEq || op > StrOpIContains {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d invalid StrView16Op %d", ErrInvalidIR, i, op)
			}
			usesStrView = true
			strViewColMask |= 1 << n.Col
			if op != StrOpIsNull && op != StrOpIsNotNull {
				strViewTargetMask |= 1 << uint8(n.Imm)
			}
		case OpStrViewHashProbe:
			if int(n.Col) >= MaxStrViewCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d StrViewHashProbe col slot %d out of [0,%d)", ErrInvalidIR, i, n.Col, MaxStrViewCols)
			}
			if n.Imm < 0 || n.Imm >= MaxStrProbeTables {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d StrViewHashProbe table slot %d out of [0,%d)", ErrInvalidIR, i, n.Imm, MaxStrProbeTables)
			}
			usesStrView = true
			strViewColMask |= 1 << n.Col
			strProbeSlotMask |= 1 << uint8(n.Imm)
		case OpSelect:
			if !validRef(int(n.C), i, types[n.B]) {
				return badRef(int(n.C), i, types[n.B])
			}
			types[i] = types[n.B]
			continue
		case OpCoalesce:
			if !validRef(int(n.B), i, types[n.A]) {
				return badRef(int(n.B), i, types[n.A])
			}
			types[i] = types[n.A]
			continue
		case OpDivConst, OpModConst:
			if n.Imm == 0 {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d division/modulo by zero", ErrInvalidIR, i)
			}
		case OpBitsetLookup:
			usesBitset = true
		case OpBitsetSlot:
			if n.Imm < 0 || n.Imm >= MaxBitsets {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d bitset slot %d out of [0,%d)", ErrInvalidIR, i, n.Imm, MaxBitsets)
			}
			bitsetSlotMask |= 1 << uint8(n.Imm)
		case OpParamI64, OpParamF64:
			if n.Imm < 0 || n.Imm >= MaxParams {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d param slot %d out of [0,%d)", ErrInvalidIR, i, n.Imm, MaxParams)
			}
			pm := uint16(1) << uint(n.Imm)
			isF64 := n.Op == OpParamF64
			if paramMask&pm != 0 && (f64ParamMask&pm != 0) != isF64 {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: node %d param slot %d used as both int64 and float64", ErrInvalidIR, i, n.Imm)
			}
			paramMask |= pm
			if isF64 {
				f64ParamMask |= pm
			}
		}

		types[i] = m.RetType
	}

	if p.FilterNode != -1 && !validRef(p.FilterNode, len(p.Nodes), TypeBool) {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: filter root invalid: %v", ErrInvalidIR, badRef(p.FilterNode, len(p.Nodes), TypeBool))
	}
	if !sm.NeedsValue && p.ValueNode != -1 {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: sink %s must have ValueNode == -1", ErrInvalidIR, sm.Name)
	}
	if sm.NeedsValue && !validRef(p.ValueNode, len(p.Nodes), sm.ValueType) {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: sink %s value root invalid: %v", ErrInvalidIR, sm.Name, badRef(p.ValueNode, len(p.Nodes), sm.ValueType))
	}

	if p.Sink == SinkMultiAgg || p.Sink == SinkHashGroupMultiAgg || p.Sink == SinkGroupMultiAgg {
		if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
			if !detailed {
				return ErrInvalidIR
			}
			return fmt.Errorf("%w: %s requires 1..%d Aggs, got %d", ErrInvalidIR, sm.Name, MaxAggs, len(p.Aggs))
		}
		for ai, a := range p.Aggs {
			switch a.Op {
			case AggCount:
				if a.ValueNode != -1 && (int(a.ValueNode) < 0 || int(a.ValueNode) >= len(p.Nodes)) {
					if !detailed {
						return ErrInvalidIR
					}
					return fmt.Errorf("%w: Aggs[%d] AggCount invalid ValueNode %d", ErrInvalidIR, ai, a.ValueNode)
				}
			case AggSumI64, AggMinI64, AggMaxI64:
				if !validRef(int(a.ValueNode), len(p.Nodes), TypeInt64) {
					if !detailed {
						return ErrInvalidIR
					}
					return fmt.Errorf("%w: Aggs[%d] value root invalid: %v", ErrInvalidIR, ai, badRef(int(a.ValueNode), len(p.Nodes), TypeInt64))
				}
			case AggArgMaxI64, AggArgMinI64:
				if p.Sink != SinkHashGroupMultiAgg && p.Sink != SinkGroupMultiAgg {
					if !detailed {
						return ErrInvalidIR
					}
					return fmt.Errorf("%w: Aggs[%d] ArgMax/ArgMin only valid on SinkHashGroupMultiAgg or SinkGroupMultiAgg", ErrInvalidIR, ai)
				}
				if !validRef(int(a.ValueNode), len(p.Nodes), TypeInt64) {
					if !detailed {
						return ErrInvalidIR
					}
					return fmt.Errorf("%w: Aggs[%d] value root invalid: %v", ErrInvalidIR, ai, badRef(int(a.ValueNode), len(p.Nodes), TypeInt64))
				}
			case AggSumF64, AggMinF64, AggMaxF64:
				usesF64 = true
				if !validRef(int(a.ValueNode), len(p.Nodes), TypeFloat64) {
					if !detailed {
						return ErrInvalidIR
					}
					return fmt.Errorf("%w: Aggs[%d] value root invalid: %v", ErrInvalidIR, ai, badRef(int(a.ValueNode), len(p.Nodes), TypeFloat64))
				}
			default:
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: Aggs[%d] invalid AggOp %d", ErrInvalidIR, ai, a.Op)
			}
		}
	}

	if sm.NeedsGroup {
		if p.GroupCol < 0 || p.GroupCol >= p.NumCols {
			if !detailed {
				return ErrInvalidIR
			}
			return fmt.Errorf("%w: GroupCol %d out of [0,%d)", ErrInvalidIR, p.GroupCol, p.NumCols)
		}
		if p.Sink != SinkHashGroupSum && p.Sink != SinkHashGroupMinMaxSumCount && p.Sink != SinkHashGroupMultiAgg && p.Sink != SinkRadixPartition && (p.MaxGroups <= 0 || p.MaxGroups > MaxGroups) {
			if !detailed {
				return ErrInvalidIR
			}
			return fmt.Errorf("%w: MaxGroups %d out of [1,%d]", ErrInvalidIR, p.MaxGroups, MaxGroups)
		}
		if (f64Cols & (uint32(1) << uint(p.GroupCol))) != 0 {
			if !detailed {
				return ErrInvalidIR
			}
			return fmt.Errorf("%w: GroupCol %d cannot be a float64 column", ErrInvalidIR, p.GroupCol)
		}
		if (compCols & (uint32(1) << uint(p.GroupCol))) != 0 {
			if !detailed {
				return ErrInvalidIR
			}
			return fmt.Errorf("%w: GroupCol %d cannot be a compressed column", ErrInvalidIR, p.GroupCol)
		}
		usedCols |= uint32(1) << uint(p.GroupCol)
		if p.HasGroupCol2 {
			if p.Sink != SinkHashGroupSum && p.Sink != SinkHashGroupMinMaxSumCount && p.Sink != SinkHashGroupMultiAgg {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: HasGroupCol2 only valid on hash-group sinks", ErrInvalidIR)
			}
			if p.GroupCol2 < 0 || p.GroupCol2 >= p.NumCols {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: GroupCol2 %d out of [0,%d)", ErrInvalidIR, p.GroupCol2, p.NumCols)
			}
			if (f64Cols & (uint32(1) << uint(p.GroupCol2))) != 0 {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: GroupCol2 %d cannot be a float64 column", ErrInvalidIR, p.GroupCol2)
			}
			if (compCols & (uint32(1) << uint(p.GroupCol2))) != 0 {
				if !detailed {
					return ErrInvalidIR
				}
				return fmt.Errorf("%w: GroupCol2 %d cannot be a compressed column", ErrInvalidIR, p.GroupCol2)
			}
			usedCols |= uint32(1) << uint(p.GroupCol2)
		}
	} else if p.HasGroupCol2 {
		if !detailed {
			return ErrInvalidIR
		}
		return fmt.Errorf("%w: HasGroupCol2 only valid on hash-group sinks", ErrInvalidIR)
	}

	if vp == nil {
		return nil
	}
	if keepTypes {
		vp.Types = make([]ValueType, len(p.Nodes))
		copy(vp.Types, types[:len(p.Nodes)])
	}
	vp.UsedCol = usedCols
	vp.F64ColMask = f64Cols
	vp.CompressedColMask = compCols
	vp.ALPColMask = alpCols
	vp.CompressedColWidth = compWidths
	vp.UsesF64 = usesF64
	vp.UsesBitset = usesBitset
	vp.UsesProbe = usesProbe
	vp.UsesProbeVals = usesProbeVals
	vp.ProbeSlotMask = probeSlotMask
	vp.ProbeSlotValMask = probeSlotValMask
	vp.BloomSlotMask = bloomSlotMask
	vp.BitsetSlotMask = bitsetSlotMask
	vp.FSSTColMask = fsstColMask
	vp.JSONBColMask = jsonbColMask
	vp.RLEColMask = rleColMask
	vp.ByteSliceColMask = byteSliceColMask
	vp.UsesStrView = usesStrView
	vp.StrViewColMask = strViewColMask
	vp.StrViewTargetMask = strViewTargetMask
	vp.StrProbeSlotMask = strProbeSlotMask
	vp.ParamMask = paramMask
	vp.F64ParamMask = f64ParamMask
	vp.ParamCount = bits.OnesCount16(paramMask)
	return nil
}
