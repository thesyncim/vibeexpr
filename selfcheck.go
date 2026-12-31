package exprjit

import (
	"fmt"
	"math"
)

// VerifyAgainstOracle runs deterministic corner-case vectors through
// cp and compares every output against EvalInterpreted. Any mismatch fails
// closed so callers can fall back to the pure-Go interpreter instead of ever
// publishing silently wrong native results.
func (cp *CompiledProgram) VerifyAgainstOracle(vp *VerifiedProgram) error {
	if cp == nil || vp == nil {
		return ErrInvalidIR
	}
	p := &vp.Program

	cornerVals := [...]int64{
		math.MinInt64, math.MinInt64 + 1, -100, -7, -3, -2, -1,
		0, 1, 2, 3, 7, 63, 64, 100, math.MaxInt64 - 1, math.MaxInt64,
	}
	// Cover empty, SIMD, unrolled, and word-boundary tail lengths.
	tailLens := [...]int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17}
	maxLen := 65 // covers 64-bit null-bitmap word boundary

	// Collect any OpInBitset64 bases so boundary rows (base-1, base, base+63, base+64)
	// are always exercised during oracle verification.
	var inBases []int64
	for i := range p.Nodes {
		if p.Nodes[i].Op == OpInBitset64 {
			inBases = append(inBases, p.Nodes[i].Imm)
		}
	}

	var cols [MaxCols][]int64
	for c := range p.NumCols {
		buf := make([]int64, maxLen)
		cr, hasCR := p.ColRangeAt(c)
		hasCR = hasCR && cr.Min <= cr.Max
		if hasCR {
			var rangedBuf [24]int64
			ranged := rangedBuf[:0]
			ranged = append(ranged, cr.Min)
			if cr.Min < cr.Max {
				ranged = append(ranged, cr.Min+1)
				if cr.Max-1 > cr.Min+1 {
					ranged = append(ranged, cr.Max-1)
				}
				ranged = append(ranged, cr.Max)
			}
			mid := cr.Min + int64(uint64(cr.Max-cr.Min)>>1)
			ranged = append(ranged, mid)
			for _, cv := range cornerVals {
				if cv >= cr.Min && cv <= cr.Max && len(ranged) < len(rangedBuf) {
					ranged = append(ranged, cv)
				}
			}
			for r := range maxLen {
				buf[r] = ranged[(r+c*5)%len(ranged)]
			}
		} else {
			for r := range maxLen {
				buf[r] = cornerVals[(r+c*5)%len(cornerVals)]
			}
		}
		if len(inBases) > 0 && !(p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount) {
			b := inBases[c%len(inBases)]
			probes := [...]int64{b - 1, b, b + 1, b + 31, b + 62, b + 63, b + 64}
			for r := range min(len(probes), maxLen) {
				v := probes[r]
				if hasCR {
					if v < cr.Min {
						v = cr.Min
					} else if v > cr.Max {
						v = cr.Max
					}
				}
				buf[r] = v
			}
		}
		if p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount {
			if c == p.GroupCol {
				// Mix valid group codes [0..MaxGroups-1] with OOB codes.
				oob := [...]int64{-1, int64(p.MaxGroups), int64(p.MaxGroups) + 1, math.MinInt64, math.MaxInt64}
				for r := range maxLen {
					if r%4 == 0 {
						buf[r] = oob[(r/4)%len(oob)]
					} else {
						buf[r] = int64(r % p.MaxGroups)
					}
				}
			}
		}
		cols[c] = buf
	}

	var f64Cols [MaxCols][]float64
	f64Edges := [...]float64{
		0.0, math.Copysign(0, -1), 1.0, -1.0, 2.5, -3.25,
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		1e-308, -1e-308, 1e12, -1e12,
		math.Inf(1), math.Inf(-1), math.NaN(),
	}
	for c := range p.NumCols {
		if (vp.F64ColMask & (uint32(1) << uint(c))) != 0 {
			fb := make([]float64, maxLen)
			for r := range maxLen {
				fb[r] = f64Edges[(r+c*3)%len(f64Edges)]
			}
			f64Cols[c] = fb
		}
	}
	var compCols [MaxCols][]byte
	if vp.CompressedColMask != 0 {
		// Seed probe candidates with corner values plus program constants
		// (c-1, c, c+1) and their ZigZag encodings so compound compressed
		// predicates exercise passing rows during oracle self-check.
		probeVals := make([]int64, 0, len(cornerVals)+len(p.Nodes)*6)
		probeVals = append(probeVals, cornerVals[:]...)
		for _, n := range p.Nodes {
			if n.Op == OpConstI64 {
				c := n.Imm
				probeVals = append(probeVals, c-1, c, c+1)
				for _, v := range [3]int64{c - 1, c, c + 1} {
					zz := int64((uint64(v) << 1) ^ uint64(v>>63))
					probeVals = append(probeVals, zz)
				}
			}
		}
		for c := range p.NumCols {
			if (vp.CompressedColMask & (uint32(1) << uint(c))) == 0 {
				continue
			}
			w := int(vp.CompressedColWidth[c])
			nBytes := (maxLen*w + 7) >> 3
			buf := make([]byte, nBytes)
			for r := range maxLen {
				var u uint64
				raw := probeVals[(r+c*5)%len(probeVals)]
				switch w {
				case 2:
					u = uint64(r+c) & 0x3
					buf[r>>2] |= byte(u << (uint(r&3) * 2))
				case 4:
					u = uint64(r+c*3) & 0xF
					buf[r>>1] |= byte(u << (uint(r&1) * 4))
				case 8:
					buf[r] = byte(raw)
				case 16:
					v := uint16(raw)
					buf[r<<1] = byte(v)
					buf[(r<<1)+1] = byte(v >> 8)
				case 32:
					v := uint32(raw)
					buf[r<<2] = byte(v)
					buf[(r<<2)+1] = byte(v >> 8)
					buf[(r<<2)+2] = byte(v >> 16)
					buf[(r<<2)+3] = byte(v >> 24)
				}
			}
			compCols[c] = buf
		}
	}
	var probeKeys, probeVals []int64
	var probeOcc []uint64
	if vp.UsesProbe {
		srcKeys := []int64{math.MinInt64, -7, -1, 0, 1, 2, 7, 63, 100, math.MaxInt64}
		srcVals := []int64{-1000, 11, 22, 33, 44, 55, 66, 77, 88, 999}
		if !vp.UsesProbeVals {
			srcVals = nil
		}
		probeKeys, probeVals, probeOcc = BuildHashProbeTable(srcKeys, srcVals)
	}
	var probeSlotKeys, probeSlotVals [MaxProbeTables][]int64
	var probeSlotOcc [MaxProbeTables][]uint64
	if vp.ProbeSlotMask != 0 {
		for s := range MaxProbeTables {
			if (vp.ProbeSlotMask & (1 << uint8(s))) == 0 {
				continue
			}
			srcKeys := []int64{math.MinInt64, -7, -1, 0, 1, 2, 7, 63, 100, math.MaxInt64}
			var srcVals []int64
			if (vp.ProbeSlotValMask & (1 << uint8(s))) != 0 {
				srcVals = []int64{-1000 + int64(s), 11 + int64(s), 22, 33, 44, 55, 66, 77, 88, 999}
			}
			probeSlotKeys[s], probeSlotVals[s], probeSlotOcc[s] = BuildHashProbeTable(srcKeys, srcVals)
		}
	}
	var bloomBlocks [MaxBlooms][]uint32
	var bloomBlockMask [MaxBlooms]uint32
	if vp.BloomSlotMask != 0 {
		srcKeys := []int64{-7, 0, 1, 7, 63, 100}
		for s := range MaxBlooms {
			if (vp.BloomSlotMask & (1 << uint8(s))) != 0 {
				bloomBlocks[s], bloomBlockMask[s] = BuildBlockedBloom(srcKeys)
			}
		}
	}
	var alpScale [MaxCols]float64
	var alpExcBitmap [MaxCols][]uint64
	var alpExcVals [MaxCols][]float64
	var strViewCols [MaxStrViewCols][]StringView16
	var strViewArenas [MaxStrViewCols][]byte
	var strViewNulls [MaxStrViewCols][]uint64
	var strViewTargets [MaxStrViewCols][]byte
	var strProbeTables [MaxStrProbeTables]StrProbeTable
	if vp.UsesStrView {
		samples := []string{
			"",
			"a",
			"paid",
			"paid\x00",
			"eu-west-1",
			"eu_extended_region_value",
			"pending_long_status_label",
			"abcdefghijkl",
			"abcdefghijklm",
		}
		targetVals := [][]byte{
			[]byte("paid"),
			[]byte("eu"),
			[]byte("eu_extended_region_value"),
			[]byte(""),
		}
		for s := range MaxStrViewCols {
			if (vp.StrViewColMask & (1 << uint8(s))) != 0 {
				var arena StringArena
				col := make([]StringView16, maxLen)
				for r := range maxLen {
					col[r] = arena.AppendString(samples[(r+s)%len(samples)])
				}
				nb := make([]uint64, (maxLen+63)>>6)
				for r := 0; r < maxLen; r += 11 {
					nb[r>>6] |= uint64(1) << (uint(r) & 63)
				}
				strViewCols[s] = col
				strViewArenas[s] = arena.Bytes()
				strViewNulls[s] = nb
			}
			if (vp.StrViewTargetMask & (1 << uint8(s))) != 0 {
				strViewTargets[s] = targetVals[s%len(targetVals)]
			}
		}
		if vp.StrProbeSlotMask != 0 {
			probeEntries := [][]byte{
				[]byte(""),
				[]byte("paid"),
				[]byte("eu-west-1"),
				[]byte("eu_extended_region_value"),
				[]byte("pending_long_status_label"),
				[]byte("abcdefghijkl"),
				[]byte("abcdefghijklm"),
			}
			for s := range MaxStrProbeTables {
				if (vp.StrProbeSlotMask & (1 << uint8(s))) != 0 {
					strProbeTables[s] = BuildStrProbeTable(probeEntries)
				}
			}
		}
	}
	if vp.ALPColMask != 0 {
		for c := range p.NumCols {
			if (vp.ALPColMask & (uint32(1) << uint(c))) == 0 {
				continue
			}
			alpScale[c] = 0.01
			bm := make([]uint64, (maxLen+63)>>6)
			ev := make([]float64, maxLen)
			bm[0] = 1 | (1 << 5) | (1 << 63)
			ev[0] = -99.5
			ev[5] = math.Inf(1)
			ev[63] = math.NaN()
			alpExcBitmap[c] = bm
			alpExcVals[c] = ev
		}
	}
	var bitset []uint64
	var bitsetBits uint64
	if vp.UsesBitset {
		bitsetBits = 65
		bitset = []uint64{0x8000_0000_0000_0055, 0x1}
	}
	var bitsets [MaxBitsets][]uint64
	var bitsetSlotsBits [MaxBitsets]uint64
	if vp.BitsetSlotMask != 0 {
		for s := range MaxBitsets {
			if (vp.BitsetSlotMask & (1 << uint8(s))) != 0 {
				bitsetSlotsBits[s] = 65
				bitsets[s] = []uint64{0x8000_0000_0000_0055 ^ (uint64(s) * 0x1111_1111_1111_1111), uint64(s&1) | 1}
			}
		}
	}

	// Null bitmap modes: none, all-null, alternating, word-boundary (63/64/65).
	nullWords := (maxLen + 63) >> 6
	buildNulls := func(mode int) [MaxCols][]uint64 {
		var ns [MaxCols][]uint64
		if mode == 0 {
			return ns
		}
		for c := range p.NumCols {
			w := make([]uint64, nullWords)
			switch mode {
			case 1: // all null
				for i := range w {
					w[i] = ^uint64(0)
				}
			case 2: // alternating per-column phase
				for r := range maxLen {
					if (r+c)%2 == 0 {
						w[r>>6] |= uint64(1) << uint(r&63)
					}
				}
			case 3: // word boundary edges
				for _, r := range []int{0, 1, 3, 62, 63, 64} {
					if r < maxLen {
						w[r>>6] |= uint64(1) << uint(r&63)
					}
				}
			}
			ns[c] = w
		}
		return ns
	}

	allowSumReassoc := p.FloatMode == FloatFast
	f64Match := func(a, b float64, allowReassoc bool) bool {
		if math.IsNaN(a) && math.IsNaN(b) {
			return true
		}
		if math.Float64bits(a) == math.Float64bits(b) {
			return true
		}
		if allowReassoc && !math.IsNaN(a) && !math.IsNaN(b) && !math.IsInf(a, 0) && !math.IsInf(b, 0) {
			diff := math.Abs(a - b)
			scale := math.Max(1.0, math.Max(math.Abs(a), math.Abs(b)))
			return diff <= scale*1e-11
		}
		return false
	}

	type oracleScratch struct {
		outIndices     []uint32
		groupSums      []int64
		groupCounts    []uint64
		groupMins      []int64
		groupMaxs      []int64
		hashKeys       []int64
		hashKeys2      []int64
		hashSums       []int64
		hashCounts     []uint64
		hashMins       []int64
		hashMaxs       []int64
		hashTouched    []uint32
		outI64         []int64
		outF64         []float64
		outNulls       []uint64
		outBitmask     []uint64
		topKIdx        []int32
		topKScore      []float64
		topKI64Score   []int64
		hashAggVals    [MaxAggs][]int64
		hashAggCounts  [MaxAggs][]uint64
		hashAggArgRows [MaxAggs][]int64
	}
	const selfHashCap = 128 // power of 2 covering 65 rows with collisions
	newScratch := func() oracleScratch {
		var s oracleScratch
		switch p.Sink {
		case SinkHashGroupMultiAgg:
			s.hashKeys = make([]int64, selfHashCap)
			s.hashKeys2 = make([]int64, selfHashCap)
			s.hashCounts = make([]uint64, selfHashCap)
			s.hashTouched = make([]uint32, selfHashCap)
			for ai, a := range p.Aggs {
				s.hashAggVals[ai] = make([]int64, selfHashCap)
				s.hashAggCounts[ai] = make([]uint64, selfHashCap)
				if a.Op == AggArgMaxI64 || a.Op == AggArgMinI64 {
					s.hashAggArgRows[ai] = make([]int64, selfHashCap)
				}
			}
		case SinkGroupMultiAgg:
			for ai, a := range p.Aggs {
				s.hashAggVals[ai] = make([]int64, p.MaxGroups)
				s.hashAggCounts[ai] = make([]uint64, p.MaxGroups)
				if a.Op == AggArgMaxI64 || a.Op == AggArgMinI64 {
					s.hashAggArgRows[ai] = make([]int64, p.MaxGroups)
				}
			}
		case SinkFilterIndices:
			s.outIndices = make([]uint32, maxLen)
		case SinkGroupCodeSum, SinkGroupCodeSumF64:
			s.groupSums = make([]int64, p.MaxGroups)
			s.groupCounts = make([]uint64, p.MaxGroups)
		case SinkGroupMinMaxSumCount:
			s.groupSums = make([]int64, p.MaxGroups)
			s.groupCounts = make([]uint64, p.MaxGroups)
			s.groupMins = make([]int64, p.MaxGroups)
			s.groupMaxs = make([]int64, p.MaxGroups)
		case SinkHashGroupSum:
			s.hashKeys = make([]int64, selfHashCap)
			s.hashKeys2 = make([]int64, selfHashCap)
			s.hashSums = make([]int64, selfHashCap)
			s.hashCounts = make([]uint64, selfHashCap)
			s.hashTouched = make([]uint32, selfHashCap)
		case SinkHashGroupMinMaxSumCount:
			s.hashKeys = make([]int64, selfHashCap)
			s.hashKeys2 = make([]int64, selfHashCap)
			s.hashSums = make([]int64, selfHashCap)
			s.hashCounts = make([]uint64, selfHashCap)
			s.hashMins = make([]int64, selfHashCap)
			s.hashMaxs = make([]int64, selfHashCap)
			s.hashTouched = make([]uint32, selfHashCap)
		case SinkProjectI64:
			s.outI64 = make([]int64, maxLen)
			s.outNulls = make([]uint64, nullWords)
		case SinkProjectF64:
			s.outF64 = make([]float64, maxLen)
			s.outNulls = make([]uint64, nullWords)
		case SinkFilterBitmask:
			s.outBitmask = make([]uint64, nullWords)
		case SinkTopKF64:
			s.topKIdx = make([]int32, 4)
			s.topKScore = make([]float64, 4)
		case SinkTopKI64:
			s.topKIdx = make([]int32, 4)
			s.topKI64Score = make([]int64, 4)
		}
		return s
	}
	gotBuf := newScratch()
	wantBuf := newScratch()

	runCase := func(mode, rowCount, paramSet int, compBase int64, nulls [MaxCols][]uint64) error {
		caseName := func() string {
			if mode == 0 {
				if compBase != 0 {
					return fmt.Sprintf("nonull_n%d_p%d_cb%d", rowCount, paramSet, compBase)
				}
				return fmt.Sprintf("nonull_n%d_p%d", rowCount, paramSet)
			}
			if compBase != 0 {
				return fmt.Sprintf("nullmode%d_n%d_p%d_cb%d", mode, rowCount, paramSet, compBase)
			}
			return fmt.Sprintf("nullmode%d_n%d_p%d", mode, rowCount, paramSet)
		}
		var paramsI64 [MaxParams]int64
		var paramsF64 [MaxParams]float64
		var compressedBase [MaxCols]int64
		if compBase != 0 && vp.CompressedColMask != 0 {
			for c := range p.NumCols {
				if (vp.CompressedColMask & (uint32(1) << uint(c))) != 0 {
					compressedBase[c] = compBase
				}
			}
		}
		for s := range MaxParams {
			if paramSet == 0 {
				paramsI64[s] = cornerVals[(s*3+2)%len(cornerVals)]
				paramsF64[s] = f64Edges[(s*2+2)%len(f64Edges)]
			} else {
				paramsI64[s] = cornerVals[(s*5+7)%len(cornerVals)]
				paramsF64[s] = f64Edges[(s*3+5)%len(f64Edges)]
			}
		}
		makeInput := func(s *oracleScratch) EvalInput {
			in := EvalInput{
				RowCount:          rowCount,
				RowBase:           17,
				ParamsI64:         paramsI64,
				ParamsF64:         paramsF64,
				CompressedBase:    compressedBase,
				Bitset:            bitset,
				BitsetBits:        bitsetBits,
				Bitsets:           bitsets,
				BitsetSlotsBits:   bitsetSlotsBits,
				ProbeKeys:         probeKeys,
				ProbeVals:         probeVals,
				ProbeOccupied:     probeOcc,
				ProbeSlotKeys:     probeSlotKeys,
				ProbeSlotVals:     probeSlotVals,
				ProbeSlotOccupied: probeSlotOcc,
				BloomBlocks:       bloomBlocks,
				BloomBlockMask:    bloomBlockMask,
				ALPScale:          alpScale,
				StrViewArenas:     strViewArenas,
				StrViewTargets:    strViewTargets,
				StrProbeTables:    strProbeTables,
			}
			if vp.UsesStrView && rowCount > 0 {
				nw := (rowCount + 63) >> 6
				for s := range MaxStrViewCols {
					if (vp.StrViewColMask & (1 << uint8(s))) != 0 {
						in.StrViewCols[s] = strViewCols[s][:rowCount]
						in.StrViewNulls[s] = strViewNulls[s][:nw]
					}
				}
			}
			for c := range p.NumCols {
				if (vp.ALPColMask&(uint32(1)<<uint(c))) != 0 && rowCount > 0 {
					nw := (rowCount + 63) >> 6
					in.ALPExcBitmap[c] = alpExcBitmap[c][:nw]
					in.ALPExcVals[c] = alpExcVals[c][:rowCount]
				}
			}
			for c := range p.NumCols {
				if (vp.F64ColMask & (uint32(1) << uint(c))) != 0 {
					in.F64Cols[c] = f64Cols[c][:rowCount]
				} else if (vp.CompressedColMask & (uint32(1) << uint(c))) != 0 {
					nb := (rowCount*int(vp.CompressedColWidth[c]) + 7) >> 3
					in.CompressedCols[c] = compCols[c][:nb]
				} else {
					in.Cols[c] = cols[c][:rowCount]
				}
				if len(nulls[c]) > 0 {
					nw := (rowCount + 63) >> 6
					in.ColNulls[c] = nulls[c][:nw]
				}
			}
			if p.Sink == SinkFilterIndices && rowCount > 0 {
				clear(s.outIndices[:rowCount])
				in.OutIndices = s.outIndices[:rowCount]
			}
			if p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount || p.Sink == SinkGroupCodeSumF64 {
				clear(s.groupSums)
				clear(s.groupCounts)
				in.GroupSums = s.groupSums
				in.GroupCounts = s.groupCounts
			}
			if p.Sink == SinkGroupMinMaxSumCount {
				clear(s.groupMins)
				clear(s.groupMaxs)
				in.GroupMins = s.groupMins
				in.GroupMaxs = s.groupMaxs
			}
			if p.Sink == SinkHashGroupSum || p.Sink == SinkHashGroupMinMaxSumCount || p.Sink == SinkHashGroupMultiAgg {
				clear(s.hashKeys)
				clear(s.hashKeys2)
				if len(s.hashSums) > 0 {
					clear(s.hashSums)
				}
				clear(s.hashCounts)
				clear(s.hashTouched)
				in.HashKeys = s.hashKeys
				if p.HasGroupCol2 {
					in.HashKeys2 = s.hashKeys2
				}
				in.HashSums = s.hashSums
				in.HashCounts = s.hashCounts
				in.HashTouched = s.hashTouched
			}
			if p.Sink == SinkHashGroupMultiAgg || p.Sink == SinkGroupMultiAgg {
				for ai := range p.Aggs {
					clear(s.hashAggVals[ai])
					clear(s.hashAggCounts[ai])
					in.HashAggVals[ai] = s.hashAggVals[ai]
					in.HashAggCounts[ai] = s.hashAggCounts[ai]
					if len(s.hashAggArgRows[ai]) > 0 {
						for sl := range s.hashAggArgRows[ai] {
							s.hashAggArgRows[ai][sl] = -1
						}
						in.HashAggArgRows[ai] = s.hashAggArgRows[ai]
					}
				}
			}
			if p.Sink == SinkHashGroupMinMaxSumCount {
				clear(s.hashMins)
				clear(s.hashMaxs)
				in.HashMins = s.hashMins
				in.HashMaxs = s.hashMaxs
			}
			if p.Sink == SinkProjectI64 && rowCount > 0 {
				nw := (rowCount + 63) >> 6
				clear(s.outI64[:rowCount])
				clear(s.outNulls[:nw])
				in.OutI64 = s.outI64[:rowCount]
				in.OutNulls = s.outNulls[:nw]
			}
			if p.Sink == SinkProjectF64 && rowCount > 0 {
				nw := (rowCount + 63) >> 6
				clear(s.outF64[:rowCount])
				clear(s.outNulls[:nw])
				in.OutF64 = s.outF64[:rowCount]
				in.OutNulls = s.outNulls[:nw]
			}
			if p.Sink == SinkFilterBitmask && rowCount > 0 {
				nw := (rowCount + 63) >> 6
				clear(s.outBitmask[:nw])
				in.OutBitmask = s.outBitmask[:nw]
			}
			if p.Sink == SinkTopKF64 {
				clear(s.topKIdx)
				clear(s.topKScore)
				in.TopK = 4
				in.OutTopKIdx = s.topKIdx
				in.OutTopKScore = s.topKScore
			}
			if p.Sink == SinkTopKI64 {
				clear(s.topKIdx)
				clear(s.topKI64Score)
				in.TopK = 4
				in.OutTopKIdx = s.topKIdx
				in.OutTopKI64Score = s.topKI64Score
			}
			return in
		}

		inGot := makeInput(&gotBuf)
		inWant := makeInput(&wantBuf)
		var got, want EvalResult
		if err := cp.Eval(&inGot, &got); err != nil {
			return fmt.Errorf("selfcheck %s: compiled eval failed: %w", caseName(), err)
		}
		if err := EvalInterpreted(p, &inWant, &want); err != nil {
			return fmt.Errorf("selfcheck %s: oracle eval failed: %w", caseName(), err)
		}
		if got.Count != want.Count || got.Sum != want.Sum || got.Min != want.Min || got.Max != want.Max || got.HasMin != want.HasMin ||
			got.HashOverflow != want.HashOverflow ||
			!f64Match(got.SumF64, want.SumF64, allowSumReassoc) ||
			!f64Match(got.MinF64, want.MinF64, false) ||
			!f64Match(got.MaxF64, want.MaxF64, false) {
			return fmt.Errorf("selfcheck %s: result mismatch got=%+v want=%+v", caseName(), got, want)
		}
		if p.Sink == SinkHashGroupSum || p.Sink == SinkHashGroupMinMaxSumCount || p.Sink == SinkHashGroupMultiAgg {
			if got.HashGroups != want.HashGroups {
				return fmt.Errorf("selfcheck %s: HashGroups got=%d want=%d", caseName(), got.HashGroups, want.HashGroups)
			}
			for s := range selfHashCap {
				if inGot.HashCounts[s] != inWant.HashCounts[s] || inGot.HashKeys[s] != inWant.HashKeys[s] ||
					(p.Sink != SinkHashGroupMultiAgg && inGot.HashSums[s] != inWant.HashSums[s]) ||
					(p.HasGroupCol2 && inGot.HashKeys2[s] != inWant.HashKeys2[s]) {
					return fmt.Errorf("selfcheck %s: hash slot %d got=(k=%d c=%d) want=(k=%d c=%d)",
						caseName(), s, inGot.HashKeys[s], inGot.HashCounts[s],
						inWant.HashKeys[s], inWant.HashCounts[s])
				}
				if p.Sink == SinkHashGroupMinMaxSumCount && inWant.HashCounts[s] != 0 {
					if inGot.HashMins[s] != inWant.HashMins[s] || inGot.HashMaxs[s] != inWant.HashMaxs[s] {
						return fmt.Errorf("selfcheck %s: hash slot %d minmax got=(%d,%d) want=(%d,%d)",
							caseName(), s, inGot.HashMins[s], inGot.HashMaxs[s], inWant.HashMins[s], inWant.HashMaxs[s])
					}
				}
			}
		}
		if p.Sink == SinkHashGroupMultiAgg || p.Sink == SinkGroupMultiAgg {
			slots := selfHashCap
			if p.Sink == SinkGroupMultiAgg {
				slots = p.MaxGroups
			}
			for ai, a := range p.Aggs {
				for s := range slots {
					if inGot.HashAggCounts[ai][s] != inWant.HashAggCounts[ai][s] {
						return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d count got=%d want=%d", caseName(), ai, s, inGot.HashAggCounts[ai][s], inWant.HashAggCounts[ai][s])
					}
					if a.Op == AggCount || inWant.HashAggCounts[ai][s] == 0 {
						continue
					}
					gv, wv := inGot.HashAggVals[ai][s], inWant.HashAggVals[ai][s]
					switch a.Op {
					case AggSumF64, AggMinF64, AggMaxF64:
						if !f64Match(math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv)), allowSumReassoc && a.Op == AggSumF64) {
							return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d f64 got=%v want=%v", caseName(), ai, s, math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv)))
						}
					default:
						if gv != wv {
							return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d val got=%d want=%d", caseName(), ai, s, gv, wv)
						}
						if (a.Op == AggArgMaxI64 || a.Op == AggArgMinI64) && inGot.HashAggArgRows[ai][s] != inWant.HashAggArgRows[ai][s] {
							return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d argRow got=%d want=%d", caseName(), ai, s, inGot.HashAggArgRows[ai][s], inWant.HashAggArgRows[ai][s])
						}
					}
				}
			}
		}
		if p.Sink == SinkMultiAgg {
			for ai, a := range p.Aggs {
				ga, wa := got.AggResults[ai], want.AggResults[ai]
				if ga.Count != wa.Count || ga.HasVal != wa.HasVal {
					return fmt.Errorf("selfcheck %s: agg[%d] op=%d count/hasVal got=(%d,%t) want=(%d,%t)", caseName(), ai, a.Op, ga.Count, ga.HasVal, wa.Count, wa.HasVal)
				}
				switch a.Op {
				case AggSumI64:
					if ga.SumI64 != wa.SumI64 {
						return fmt.Errorf("selfcheck %s: agg[%d] SumI64 got=%d want=%d", caseName(), ai, ga.SumI64, wa.SumI64)
					}
				case AggMinI64:
					if wa.HasVal && ga.MinI64 != wa.MinI64 {
						return fmt.Errorf("selfcheck %s: agg[%d] MinI64 got=%d want=%d", caseName(), ai, ga.MinI64, wa.MinI64)
					}
				case AggMaxI64:
					if wa.HasVal && ga.MaxI64 != wa.MaxI64 {
						return fmt.Errorf("selfcheck %s: agg[%d] MaxI64 got=%d want=%d", caseName(), ai, ga.MaxI64, wa.MaxI64)
					}
				case AggSumF64:
					if !f64Match(ga.SumF64, wa.SumF64, allowSumReassoc) {
						return fmt.Errorf("selfcheck %s: agg[%d] SumF64 got=%g want=%g", caseName(), ai, ga.SumF64, wa.SumF64)
					}
				case AggMinF64:
					if wa.HasVal && !f64Match(ga.MinF64, wa.MinF64, false) {
						return fmt.Errorf("selfcheck %s: agg[%d] MinF64 got=%g want=%g", caseName(), ai, ga.MinF64, wa.MinF64)
					}
				case AggMaxF64:
					if wa.HasVal && !f64Match(ga.MaxF64, wa.MaxF64, false) {
						return fmt.Errorf("selfcheck %s: agg[%d] MaxF64 got=%g want=%g", caseName(), ai, ga.MaxF64, wa.MaxF64)
					}
				}
			}
		}
		if p.Sink == SinkProjectI64 && rowCount > 0 {
			for r := range rowCount {
				wantNull := (inWant.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
				gotNull := (inGot.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
				if gotNull != wantNull {
					return fmt.Errorf("selfcheck %s: OutNulls[%d] got=%v want=%v", caseName(), r, gotNull, wantNull)
				}
				if !wantNull && inGot.OutI64[r] != inWant.OutI64[r] {
					return fmt.Errorf("selfcheck %s: OutI64[%d] got=%d want=%d", caseName(), r, inGot.OutI64[r], inWant.OutI64[r])
				}
			}
		}
		if p.Sink == SinkProjectF64 && rowCount > 0 {
			for r := range rowCount {
				wantNull := (inWant.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
				gotNull := (inGot.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
				if gotNull != wantNull {
					return fmt.Errorf("selfcheck %s: OutNulls[%d] got=%v want=%v", caseName(), r, gotNull, wantNull)
				}
				if !wantNull && !f64Match(inGot.OutF64[r], inWant.OutF64[r], false) {
					return fmt.Errorf("selfcheck %s: OutF64[%d] got=%g want=%g", caseName(), r, inGot.OutF64[r], inWant.OutF64[r])
				}
			}
		}
		if p.Sink == SinkFilterBitmask && rowCount > 0 {
			nw := (rowCount + 63) >> 6
			for w := range nw {
				if inGot.OutBitmask[w] != inWant.OutBitmask[w] {
					return fmt.Errorf("selfcheck %s: OutBitmask[%d] got=%#x want=%#x", caseName(), w, inGot.OutBitmask[w], inWant.OutBitmask[w])
				}
			}
		}
		if p.Sink == SinkTopKF64 {
			for k := range int(want.Count) {
				if inGot.OutTopKIdx[k] != inWant.OutTopKIdx[k] || !f64Match(inGot.OutTopKScore[k], inWant.OutTopKScore[k], false) {
					return fmt.Errorf("selfcheck %s: topK[%d] got=(%d,%g) want=(%d,%g)",
						caseName(), k, inGot.OutTopKIdx[k], inGot.OutTopKScore[k], inWant.OutTopKIdx[k], inWant.OutTopKScore[k])
				}
			}
		}
		if p.Sink == SinkTopKI64 {
			for k := range int(want.Count) {
				if inGot.OutTopKIdx[k] != inWant.OutTopKIdx[k] || inGot.OutTopKI64Score[k] != inWant.OutTopKI64Score[k] {
					return fmt.Errorf("selfcheck %s: topKI64[%d] got=(%d,%d) want=(%d,%d)",
						caseName(), k, inGot.OutTopKIdx[k], inGot.OutTopKI64Score[k], inWant.OutTopKIdx[k], inWant.OutTopKI64Score[k])
				}
			}
		}
		if p.Sink == SinkFilterIndices && rowCount > 0 {
			for i := range int(want.Count) {
				if inGot.OutIndices[i] != inWant.OutIndices[i] {
					return fmt.Errorf("selfcheck %s: OutIndices[%d] got=%d want=%d", caseName(), i, inGot.OutIndices[i], inWant.OutIndices[i])
				}
			}
		}
		if p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount || p.Sink == SinkGroupCodeSumF64 {
			for g := range p.MaxGroups {
				if inGot.GroupCounts[g] != inWant.GroupCounts[g] {
					return fmt.Errorf("selfcheck %s: group %d count got=%d want=%d", caseName(), g, inGot.GroupCounts[g], inWant.GroupCounts[g])
				}
				if p.Sink == SinkGroupCodeSumF64 {
					if !f64Match(math.Float64frombits(uint64(inGot.GroupSums[g])), math.Float64frombits(uint64(inWant.GroupSums[g])), false) {
						return fmt.Errorf("selfcheck %s: group %d f64 sum mismatch", caseName(), g)
					}
				} else if inGot.GroupSums[g] != inWant.GroupSums[g] {
					return fmt.Errorf("selfcheck %s: group %d got=(c=%d s=%d) want=(c=%d s=%d)",
						caseName(), g, inGot.GroupCounts[g], inGot.GroupSums[g], inWant.GroupCounts[g], inWant.GroupSums[g])
				}
				if p.Sink == SinkGroupMinMaxSumCount && inWant.GroupCounts[g] > 0 {
					if inGot.GroupMins[g] != inWant.GroupMins[g] || inGot.GroupMaxs[g] != inWant.GroupMaxs[g] {
						return fmt.Errorf("selfcheck %s: group %d minmax got=(%d,%d) want=(%d,%d)",
							caseName(), g, inGot.GroupMins[g], inGot.GroupMaxs[g], inWant.GroupMins[g], inWant.GroupMaxs[g])
					}
				}
			}
		}
		return nil
	}

	// Test every tail length with no nulls (hits SIMD / unrolled fast paths).
	noNulls := buildNulls(0)
	for _, n := range tailLens {
		if err := runCase(0, n, 0, 0, noNulls); err != nil {
			return err
		}
	}
	// If the program uses compressed columns, exercise non-zero positive and negative CompressedBase.
	if vp.CompressedColMask != 0 {
		for _, cb := range []int64{1000, -1000} {
			for _, n := range []int{0, 1, 7, 17, 65} {
				if err := runCase(0, n, 0, cb, noNulls); err != nil {
					return err
				}
			}
		}
	}
	// If the program uses runtime parameters, prove parameter slot loading with a second distinct param set.
	if vp.ParamMask != 0 {
		for _, n := range []int{0, 1, 7, 17, 65} {
			if err := runCase(0, n, 1, 0, noNulls); err != nil {
				return err
			}
		}
	}
	// Test 3VL null combos at full 65-row word boundary plus 17-row tail.
	for mode := 1; mode <= 3; mode++ {
		ns := buildNulls(mode)
		for _, n := range []int{17, 65} {
			if err := runCase(mode, n, 0, 0, ns); err != nil {
				return err
			}
			if vp.ParamMask != 0 && n == 65 {
				if err := runCase(mode, n, 1, 0, ns); err != nil {
					return err
				}
			}
		}
	}
	return nil
}
