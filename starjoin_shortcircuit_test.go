package exprjit

import (
	"slices"
	"testing"
)

func buildTestBloomAndHash(buildKeys []int64) (pKeys []int64, pOcc []uint64, blocks []uint32, mask uint32) {
	capSz := 16
	for capSz < len(buildKeys)*2 {
		capSz <<= 1
	}
	pKeys = make([]int64, capSz)
	pOcc = make([]uint64, (capSz+63)>>6)
	slotMask := uint64(capSz - 1)
	for _, k := range buildKeys {
		s := HashMix64(uint64(k)) & slotMask
		for (pOcc[s>>6]>>(s&63))&1 != 0 {
			if pKeys[s] == k {
				break
			}
			s = (s + 1) & slotMask
		}
		pKeys[s] = k
		pOcc[s>>6] |= 1 << (s & 63)
	}

	nBlocks := 16
	for nBlocks < len(buildKeys)/2 {
		nBlocks <<= 1
	}
	blocks = make([]uint32, nBlocks*8)
	mask = uint32(nBlocks - 1)
	for _, k := range buildKeys {
		h := HashMix64(uint64(k))
		base := uint64(uint32(h)&mask) << 3
		h2 := uint32(h >> 32)
		for p := range uint32(4) {
			w := (h2 >> (p * 3)) & 7
			b := (h2 >> (12 + p*5)) & 31
			blocks[base+uint64(w)] |= 1 << b
		}
	}
	return pKeys, pOcc, blocks, mask
}

func TestStarJoinBloomShortCircuitParity(t *testing.T) {
	build0 := make([]int64, 512)
	for i := range build0 {
		build0[i] = int64(i * 10)
	}
	build1 := make([]int64, 256)
	for i := range build1 {
		build1[i] = int64(i * 20)
	}
	pk0, po0, bb0, bm0 := buildTestBloomAndHash(build0)
	pk1, po1, bb1, bm1 := buildTestBloomAndHash(build1)

	const nRows = 1024
	col0 := make([]int64, nRows)
	col1 := make([]int64, nRows)
	vals := make([]int64, nRows)
	nulls0 := make([]uint64, (nRows+63)>>6)
	for r := range nRows {
		col0[r] = int64(r * 5) // mix of hits & misses
		col1[r] = int64(r * 10)
		vals[r] = int64(r + 1)
		if r%13 == 0 {
			nulls0[r>>6] |= 1 << uint(r&63)
		}
	}

	makeInput := func(emptyBloom bool) *EvalInput {
		in := &EvalInput{
			RowCount:    nRows,
			Cols:        [MaxCols][]int64{0: col0, 1: col1, 2: vals},
			ColNulls:    [MaxCols][]uint64{0: nulls0},
			OutIndices:  make([]uint32, nRows),
			OutBitmask:  make([]uint64, (nRows+63)>>6),
			GroupSums:   make([]int64, 8),
			GroupCounts: make([]uint64, 8),
		}
		in.ProbeSlotKeys[0], in.ProbeSlotOccupied[0] = pk0, po0
		in.ProbeSlotKeys[1], in.ProbeSlotOccupied[1] = pk1, po1
		if !emptyBloom {
			in.BloomBlocks[0], in.BloomBlockMask[0] = bb0, bm0
			in.BloomBlocks[1], in.BloomBlockMask[1] = bb1, bm1
		}
		return in
	}

	cases := []struct {
		name string
		prog Program
	}{
		{
			name: "BloomAndHash/FilterIndices",
			prog: Program{
				NumCols: 3, FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkFilterIndices,
				Nodes: []Node{
					ColRef(0),
					{Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0},
					{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
					Binary(OpAnd, 1, 2),
				},
			},
		},
		{
			name: "BloomAndHash/Count",
			prog: Program{
				NumCols: 3, FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
				Nodes: []Node{
					ColRef(0),
					{Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0},
					{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
					Binary(OpAnd, 1, 2),
				},
			},
		},
		{
			name: "BloomAndHash/SumI64",
			prog: Program{
				NumCols: 3, FilterNode: 3, ValueNode: 4, GroupCol: -1, Sink: SinkSumI64,
				Nodes: []Node{
					ColRef(0),
					{Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0},
					{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
					Binary(OpAnd, 1, 2),
					ColRef(2),
				},
			},
		},
		{
			name: "TwoWayStarJoin/MinMaxSumCount",
			prog: Program{
				NumCols: 3, FilterNode: 8, ValueNode: 9, GroupCol: -1, Sink: SinkMinMaxSumCount,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					{Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0},
					{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
					Binary(OpAnd, 2, 3),
					{Op: OpBloomProbe, A: 1, B: -1, C: -1, Imm: 1},
					{Op: OpHashProbeSlotExists, A: 1, B: -1, C: -1, Imm: 1},
					Binary(OpAnd, 5, 6),
					Binary(OpAnd, 4, 7),
					ColRef(2),
				},
			},
		},
		{
			name: "Negative/NotBloomAndHash",
			prog: Program{
				NumCols: 3, FilterNode: 4, ValueNode: -1, GroupCol: -1, Sink: SinkFilterIndices,
				Nodes: []Node{
					ColRef(0),
					{Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0},
					{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
					Binary(OpAnd, 1, 2),
					Unary(OpNot, 3),
				},
			},
		},
		{
			name: "Negative/FilterBitmask",
			prog: Program{
				NumCols: 3, FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkFilterBitmask,
				Nodes: []Node{
					ColRef(0),
					{Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0},
					{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
					Binary(OpAnd, 1, 2),
				},
			},
		},
	}

	cc := NewCodeCache(0)
	defer cc.Close()

	for _, tc := range cases {
		for _, emptyBloom := range []bool{false, true} {
			inRef := makeInput(emptyBloom)
			var resRef EvalResult
			if err := EvalInterpreted(&tc.prog, inRef, &resRef); err != nil {
				t.Fatalf("%s (emptyBloom=%v) interp: %v", tc.name, emptyBloom, err)
			}

			// Verify AMD64 emission + static verifier + emulator parity.
			vp, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("%s VerifyIR: %v", tc.name, err)
			}
			amdCode, err := vp.EmitAMD64StarJoin()
			if err != nil {
				t.Fatalf("%s EmitAMD64StarJoin: %v", tc.name, err)
			}
			if err := VerifyAMD64Code(amdCode); err != nil {
				t.Fatalf("%s VerifyAMD64Code: %v", tc.name, err)
			}

			// Verify native (ARM64/AMD64) execution parity via CodeCache.
			cp, err := cc.Compile(&tc.prog)
			if err != nil {
				t.Fatalf("%s Compile: %v", tc.name, err)
			}
			if NativeJITSupported() && !cp.IsNative() {
				t.Fatalf("%s expected native JIT, got fallback: %s", tc.name, cp.Explain())
			}
			inGot := makeInput(emptyBloom)
			var resGot EvalResult
			if err := cp.Eval(inGot, &resGot); err != nil {
				t.Fatalf("%s (emptyBloom=%v) Eval: %v", tc.name, emptyBloom, err)
			}
			if resGot.Count != resRef.Count || resGot.Sum != resRef.Sum || resGot.Min != resRef.Min || resGot.Max != resRef.Max || resGot.HasMin != resRef.HasMin {
				t.Fatalf("%s (emptyBloom=%v) mismatch: got=%+v want=%+v", tc.name, emptyBloom, resGot, resRef)
			}
			if tc.prog.Sink == SinkFilterIndices && !slices.Equal(inGot.OutIndices[:resGot.Count], inRef.OutIndices[:resRef.Count]) {
				t.Fatalf("%s (emptyBloom=%v) OutIndices mismatch", tc.name, emptyBloom)
			}
			if tc.prog.Sink == SinkFilterBitmask && !slices.Equal(inGot.OutBitmask, inRef.OutBitmask) {
				t.Fatalf("%s (emptyBloom=%v) OutBitmask mismatch", tc.name, emptyBloom)
			}
		}
	}
}

func BenchmarkStarJoinBloomShortCircuit(b *testing.B) {
	const nBuild = 4096
	const nProbe = 65536
	buildKeys := make([]int64, nBuild)
	for i := range buildKeys {
		buildKeys[i] = int64(i * 100)
	}
	pk, po, bb, bm := buildTestBloomAndHash(buildKeys)

	for _, pct := range []int{1, 10} {
		keys := make([]int64, nProbe)
		for i := range keys {
			if i%100 < pct {
				keys[i] = buildKeys[i%nBuild]
			} else {
				keys[i] = int64(nBuild*100 + i*100 + 1)
			}
		}
		progBloom := Program{
			NumCols: 1, FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkFilterIndices,
			Nodes: []Node{
				ColRef(0),
				{Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0},
				{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
				Binary(OpAnd, 1, 2),
			},
		}
		progHash := Program{
			NumCols: 1, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkFilterIndices,
			Nodes: []Node{
				ColRef(0),
				{Op: OpHashProbeSlotExists, A: 0, B: -1, C: -1, Imm: 0},
			},
		}
		cc := NewCodeCache(0)
		defer cc.Close()
		cpBloom, err := cc.Compile(&progBloom)
		if err != nil {
			b.Fatal(err)
		}
		cpHash, err := cc.Compile(&progHash)
		if err != nil {
			b.Fatal(err)
		}
		in := &EvalInput{
			RowCount:   nProbe,
			Cols:       [MaxCols][]int64{0: keys},
			OutIndices: make([]uint32, nProbe),
		}
		in.ProbeSlotKeys[0], in.ProbeSlotOccupied[0] = pk, po
		in.BloomBlocks[0], in.BloomBlockMask[0] = bb, bm
		var res EvalResult
		b.Run(func() string {
			if pct == 1 {
				return "sel=1pct/BloomShortCircuit"
			}
			return "sel=10pct/BloomShortCircuit"
		}(), func(b *testing.B) {
			b.ReportAllocs()
			for range b.N {
				res = EvalResult{}
				if err := cpBloom.Eval(in, &res); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(func() string {
			if pct == 1 {
				return "sel=1pct/HashOnly"
			}
			return "sel=10pct/HashOnly"
		}(), func(b *testing.B) {
			b.ReportAllocs()
			for range b.N {
				res = EvalResult{}
				if err := cpHash.Eval(in, &res); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
