package exprjit

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

var (
	benchSOTAV2SinkI64 int64
	benchSOTAV2SinkU64 uint64
	benchSOTAV2SinkF64 float64
)

func packALPF64Rows(vals []uint64, width uint) []byte {
	n := len(vals)
	out := make([]byte, (n*int(width)+7)>>3)
	for r, v := range vals {
		switch width {
		case 8:
			out[r] = byte(v)
		case 16:
			off := r << 1
			out[off] = byte(v)
			out[off+1] = byte(v >> 8)
		}
	}
	return out
}

func unpackALPF64RowsInto(dst []float64, packed []byte, rows int, width uint, base int64, scale float64, excBitmap []uint64, excVals []float64) {
	hasExc := len(excBitmap) > 0
	for r := range rows {
		if hasExc && (excBitmap[r>>6]&(uint64(1)<<(uint(r)&63))) != 0 {
			dst[r] = excVals[r]
		} else {
			dst[r] = float64(int64(readPackedUint(packed, r, width))+base) * scale
		}
	}
}

// BenchmarkSOTAV2StarJoin5Table benchmarks a 5-table Star-Join (SSB Q4-style)
// over 65,536 fact rows: 4 LIP blocked Bloom filters + 2 hash-join payload probes
// + fact filter + GROUP BY / SUM.
func BenchmarkSOTAV2StarJoin5Table(b *testing.B) {
	const (
		factRows = 65536
		custDim  = 2048
		suppDim  = 1024
		partDim  = 4096
		dateDim  = 128
		hashCap  = 64 // power-of-2 group table capacity for year/category buckets
	)

	buildDim := func(n int, seed uint64) (allKeys, passKeys, passVals []int64, goSet map[int64]struct{}, goMap map[int64]int64, keepDiv int) {
		allKeys = make([]int64, n)
		goSet = make(map[int64]struct{}, n/4)
		goMap = make(map[int64]int64, n/4)
		keepDiv = 5 // ~20% default
		switch seed {
		case 1:
			keepDiv = 6 // customer: ~16.7%
		case 2:
			keepDiv = 5 // supplier: ~20%
		case 3:
			keepDiv = 4 // part: ~25%
		case 4:
			keepDiv = 2 // date: ~50%
		}
		for i := range n {
			k := int64(HashMix64(seed*0x9e3779b97f4a7c15 + uint64(i+1)))
			allKeys[i] = k
			if i%keepDiv == 0 {
				v := int64(i&0x7) + 1 // small positive payload (nation/category)
				passKeys = append(passKeys, k)
				passVals = append(passVals, v)
				goSet[k] = struct{}{}
				goMap[k] = v
			}
		}
		return allKeys, passKeys, passVals, goSet, goMap, keepDiv
	}

	custAll, custPass, _, custSet, _, _ := buildDim(custDim, 1)
	suppAll, suppPass, suppVals, _, suppMap, _ := buildDim(suppDim, 2)
	partAll, partPass, partVals, _, partMap, _ := buildDim(partDim, 3)
	dateAll, datePass, _, dateSet, _, _ := buildDim(dateDim, 4)

	// Fact table columns.
	fkCust := make([]int64, factRows)
	fkSupp := make([]int64, factRows)
	fkPart := make([]int64, factRows)
	fkDate := make([]int64, factRows)
	revenue := make([]int64, factRows)
	supplyCost := make([]int64, factRows)
	grpYear := make([]int64, factRows)

	x := uint64(0x123456789abcdef0)
	for r := range factRows {
		x = HashMix64(x + 1)
		fkCust[r] = custAll[int(x%uint64(custDim))]
		x = HashMix64(x + 1)
		fkSupp[r] = suppAll[int(x%uint64(suppDim))]
		x = HashMix64(x + 1)
		fkPart[r] = partAll[int(x%uint64(partDim))]
		x = HashMix64(x + 1)
		fkDate[r] = dateAll[int(x%uint64(dateDim))]
		x = HashMix64(x + 1)
		revenue[r] = int64(1000 + (x & 0x3FFF))
		supplyCost[r] = int64(500 + ((x >> 16) & 0x1FFF))
		grpYear[r] = int64(1992 + (r & 0x7))
	}

	// Build 4 LIP blocked Bloom filters + 4 hash-probe tables (slots 0,3 exists; slots 1,2 payload).
	var in EvalInput
	in.RowCount = factRows
	in.Cols[0] = fkCust
	in.Cols[1] = fkSupp
	in.Cols[2] = fkPart
	in.Cols[3] = fkDate
	in.Cols[4] = revenue
	in.Cols[5] = supplyCost
	in.Cols[6] = grpYear

	in.BloomBlocks[0], in.BloomBlockMask[0] = BuildBlockedBloom(custPass)
	in.BloomBlocks[1], in.BloomBlockMask[1] = BuildBlockedBloom(suppPass)
	in.BloomBlocks[2], in.BloomBlockMask[2] = BuildBlockedBloom(partPass)
	in.BloomBlocks[3], in.BloomBlockMask[3] = BuildBlockedBloom(datePass)

	in.ProbeSlotKeys[0], _, in.ProbeSlotOccupied[0] = BuildHashProbeTable(custPass, nil)
	in.ProbeSlotKeys[1], in.ProbeSlotVals[1], in.ProbeSlotOccupied[1] = BuildHashProbeTable(suppPass, suppVals)
	in.ProbeSlotKeys[2], in.ProbeSlotVals[2], in.ProbeSlotOccupied[2] = BuildHashProbeTable(partPass, partVals)
	in.ProbeSlotKeys[3], _, in.ProbeSlotOccupied[3] = BuildHashProbeTable(datePass, nil)

	in.HashKeys = make([]int64, hashCap)
	in.HashSums = make([]int64, hashCap)
	in.HashCounts = make([]uint64, hashCap)

	// Fused exact SSB Q4-style program: 4 LIP Bloom filters + 2 payload probes + 2 exists probes + fact filter + GROUP BY / SUM(revenue - supplycost).
	progExact := Program{
		NumCols: 7,
		Nodes: []Node{
			ColRef(0),                 // 0: fk_cust
			ColRef(1),                 // 1: fk_supp
			ColRef(2),                 // 2: fk_part
			ColRef(3),                 // 3: fk_date
			BloomProbe(0, 0),          // 4
			BloomProbe(1, 1),          // 5
			BloomProbe(2, 2),          // 6
			BloomProbe(3, 3),          // 7
			Binary(OpAnd, 4, 5),       // 8
			Binary(OpAnd, 6, 7),       // 9
			Binary(OpAnd, 8, 9),       // 10: all 4 bloom probes
			HashProbeSlotI64(1, 1),    // 11: supp payload (s_nation)
			HashProbeSlotI64(2, 2),    // 12: part payload (p_category)
			Unary(OpIsNotNull, 11),    // 13
			Unary(OpIsNotNull, 12),    // 14
			Binary(OpAnd, 13, 14),     // 15
			HashProbeSlotExists(0, 0), // 16: exact cust check
			HashProbeSlotExists(3, 3), // 17: exact date check
			Binary(OpAnd, 16, 17),     // 18
			Binary(OpAnd, 10, 15),     // 19
			Binary(OpAnd, 19, 18),     // 20
			ColRef(4),                 // 21: revenue
			ColRef(5),                 // 22: supplyCost
			Binary(OpGt, 21, 22),      // 23: fact predicate
			Binary(OpAnd, 20, 23),     // 24: final filter
			Binary(OpSub, 21, 22),     // 25: profit = revenue - supplyCost
		},
		FilterNode: 24,
		ValueNode:  25,
		GroupCol:   6,
		Sink:       SinkHashGroupSum,
	}

	// Fused LIP program: 4 blocked Bloom filters + 2 hash-join payload probes + filter + GROUP BY / SUM.
	progLIP := Program{
		NumCols: 7,
		Nodes: []Node{
			ColRef(0),              // 0
			ColRef(1),              // 1
			ColRef(2),              // 2
			ColRef(3),              // 3
			BloomProbe(0, 0),       // 4
			BloomProbe(1, 1),       // 5
			BloomProbe(2, 2),       // 6
			BloomProbe(3, 3),       // 7
			Binary(OpAnd, 4, 5),    // 8
			Binary(OpAnd, 6, 7),    // 9
			Binary(OpAnd, 8, 9),    // 10
			HashProbeSlotI64(1, 1), // 11
			HashProbeSlotI64(2, 2), // 12
			Unary(OpIsNotNull, 11), // 13
			Unary(OpIsNotNull, 12), // 14
			Binary(OpAnd, 13, 14),  // 15
			Binary(OpAnd, 10, 15),  // 16
			ColRef(4),              // 17
			ColRef(5),              // 18
			Binary(OpGt, 17, 18),   // 19
			Binary(OpAnd, 16, 19),  // 20
			Binary(OpSub, 17, 18),  // 21
		},
		FilterNode: 20,
		ValueNode:  21,
		GroupCol:   6,
		Sink:       SinkHashGroupSum,
	}

	if _, err := VerifyIR(&progExact); err != nil {
		b.Fatal(err)
	}
	if _, err := VerifyIR(&progLIP); err != nil {
		b.Fatal(err)
	}

	// Verify exact parity: GoMultiMap vs FusedExact.
	wantGroups := make(map[int64]int64, 8)
	var wantCount uint64
	var wantSum int64
	for r := range factRows {
		if _, ok := custSet[fkCust[r]]; !ok {
			continue
		}
		if _, ok := dateSet[fkDate[r]]; !ok {
			continue
		}
		if _, ok := suppMap[fkSupp[r]]; !ok {
			continue
		}
		if _, ok := partMap[fkPart[r]]; !ok {
			continue
		}
		if revenue[r] <= supplyCost[r] {
			continue
		}
		profit := revenue[r] - supplyCost[r]
		wantGroups[grpYear[r]] += profit
		wantSum += profit
		wantCount++
	}

	clear(in.HashKeys)
	clear(in.HashSums)
	clear(in.HashCounts)
	var resExact EvalResult
	if err := EvalInterpreted(&progExact, &in, &resExact); err != nil {
		b.Fatal(err)
	}
	var gotSum int64
	for i := range hashCap {
		if in.HashCounts[i] > 0 {
			k := in.HashKeys[i]
			if in.HashSums[i] != wantGroups[k] {
				b.Fatalf("StarJoin group %d mismatch: got=%d want=%d", k, in.HashSums[i], wantGroups[k])
			}
			gotSum += in.HashSums[i]
		}
	}
	if resExact.Count != wantCount || gotSum != wantSum {
		b.Fatalf("StarJoin exact parity mismatch: got=(cnt=%d,sum=%d) want=(cnt=%d,sum=%d)",
			resExact.Count, gotSum, wantCount, wantSum)
	}

	b.Run("GoMultiMap", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(factRows * 8)
		grpSums := make(map[int64]int64, 16)
		for b.Loop() {
			clear(grpSums)
			var cnt uint64
			for r := range factRows {
				if _, ok := custSet[fkCust[r]]; !ok {
					continue
				}
				if _, ok := dateSet[fkDate[r]]; !ok {
					continue
				}
				if _, ok := suppMap[fkSupp[r]]; !ok {
					continue
				}
				if _, ok := partMap[fkPart[r]]; !ok {
					continue
				}
				if revenue[r] <= supplyCost[r] {
					continue
				}
				grpSums[grpYear[r]] += revenue[r] - supplyCost[r]
				cnt++
			}
			benchSOTAV2SinkU64 = cnt
			benchSOTAV2SinkI64 = grpSums[1992]
		}
	})

	b.Run("FusedBloomAndProbe", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(factRows * 8)
		for b.Loop() {
			clear(in.HashKeys)
			clear(in.HashSums)
			clear(in.HashCounts)
			var res EvalResult
			if err := EvalInterpreted(&progExact, &in, &res); err != nil {
				b.Fatal(err)
			}
			benchSOTAV2SinkU64 = res.Count
			benchSOTAV2SinkI64 = in.HashSums[0]
		}
	})

	b.Run("FusedBloom2Probe", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(factRows * 8)
		for b.Loop() {
			clear(in.HashKeys)
			clear(in.HashSums)
			clear(in.HashCounts)
			var res EvalResult
			if err := EvalInterpreted(&progLIP, &in, &res); err != nil {
				b.Fatal(err)
			}
			benchSOTAV2SinkU64 = res.Count
			benchSOTAV2SinkI64 = in.HashSums[0]
		}
	})
}

// BenchmarkSOTAV2ALPFloat64 compares unpack-to-[]float64 + sum vs zero-decompression
// OpColRefALP over 65,536 rows at 0% and 1% exception rates.
func BenchmarkSOTAV2ALPFloat64(b *testing.B) {
	const (
		rows  = 65536
		width = 8
		base  = int64(100)
		scale = 0.01
	)
	raw := make([]uint64, rows)
	for r := range rows {
		raw[r] = uint64(r & 0xFF)
	}
	packed := packALPF64Rows(raw, width)
	unpacked := make([]float64, rows)

	prog := Program{
		NumCols:    1,
		Nodes:      []Node{ColRefALP(0, width, base)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkSumF64,
	}
	if _, err := VerifyIR(&prog); err != nil {
		b.Fatal(err)
	}

	for _, excPct := range []int{0, 1} {
		var excBitmap []uint64
		var excVals []float64
		if excPct > 0 {
			excBitmap = make([]uint64, (rows+63)>>6)
			excVals = make([]float64, rows)
			step := 100 / excPct
			for r := 0; r < rows; r += step {
				excBitmap[r>>6] |= uint64(1) << (uint(r) & 63)
				excVals[r] = 1234.5 + float64(r%97)*0.25
			}
		}

		var in EvalInput
		in.RowCount = rows
		in.CompressedCols[0] = packed
		in.ALPScale[0] = scale
		in.ALPExcBitmap[0] = excBitmap
		in.ALPExcVals[0] = excVals

		// Verify parity before timing.
		unpackALPF64RowsInto(unpacked, packed, rows, width, base, scale, excBitmap, excVals)
		var wantSum float64
		for _, v := range unpacked {
			wantSum += v
		}
		var res EvalResult
		if err := EvalInterpreted(&prog, &in, &res); err != nil {
			b.Fatal(err)
		}
		if math.Float64bits(res.SumF64) != math.Float64bits(wantSum) {
			b.Fatalf("ALP exc=%d%% parity mismatch: got=%v want=%v", excPct, res.SumF64, wantSum)
		}

		b.Run(fmt.Sprintf("exc=%d%%/Unpack+Sum", excPct), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(packed)))
			for b.Loop() {
				unpackALPF64RowsInto(unpacked, packed, rows, width, base, scale, excBitmap, excVals)
				var s float64
				for _, v := range unpacked {
					s += v
				}
				benchSOTAV2SinkF64 = s
			}
		})
		b.Run(fmt.Sprintf("exc=%d%%/OpColRefALP", excPct), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(packed)))
			for b.Loop() {
				var r EvalResult
				if err := EvalInterpreted(&prog, &in, &r); err != nil {
					b.Fatal(err)
				}
				benchSOTAV2SinkF64 = r.SumF64
				benchSOTAV2SinkU64 = r.Count
			}
		})
	}
}

// BenchmarkSOTAV2BlockedBloom measures blocked Bloom filter probe throughput
// (ns/op & GB/s, 65,536 rows, 0 allocs/op) and build cost.
func BenchmarkSOTAV2BlockedBloom(b *testing.B) {
	const (
		probeRows = 65536
		dimKeys   = 4096
	)
	keysDim := make([]int64, dimKeys)
	for i := range dimKeys {
		keysDim[i] = int64(HashMix64(uint64(i + 1000)))
	}
	probeCol := make([]int64, probeRows)
	x := uint64(0xdeadbeefcafebabe)
	for r := range probeRows {
		x = HashMix64(x + 1)
		if (x & 1) == 0 {
			probeCol[r] = keysDim[int(x>>1)%dimKeys]
		} else {
			probeCol[r] = int64(x) | 1
		}
	}

	blocks, mask := BuildBlockedBloom(keysDim)
	var in EvalInput
	in.RowCount = probeRows
	in.Cols[0] = probeCol
	in.BloomBlocks[0] = blocks
	in.BloomBlockMask[0] = mask

	prog := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), BloomProbe(0, 0)},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	if _, err := VerifyIR(&prog); err != nil {
		b.Fatal(err)
	}

	var wantCnt uint64
	for _, k := range probeCol {
		if evalBloomProbe(blocks, mask, k) {
			wantCnt++
		}
	}
	var got EvalResult
	if err := EvalInterpreted(&prog, &in, &got); err != nil {
		b.Fatal(err)
	}
	if got.Count != wantCnt {
		b.Fatalf("BlockedBloom parity mismatch: got=%d want=%d", got.Count, wantCnt)
	}

	b.Run("Probe/OpBloomProbe", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(probeRows * 8)
		for b.Loop() {
			var res EvalResult
			if err := EvalInterpreted(&prog, &in, &res); err != nil {
				b.Fatal(err)
			}
			benchSOTAV2SinkU64 = res.Count
		}
	})
	b.Run("Probe/DirectHelper", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(probeRows * 8)
		for b.Loop() {
			var cnt uint64
			for _, k := range probeCol {
				if evalBloomProbe(blocks, mask, k) {
					cnt++
				}
			}
			benchSOTAV2SinkU64 = cnt
		}
	})
	b.Run("Build/4096Keys", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			bl, m := BuildBlockedBloom(keysDim)
			benchSOTAV2SinkU64 = uint64(bl[0]) ^ uint64(m)
		}
	})
}

// BenchmarkSOTAV2TopKI64 measures SinkTopKI64 (K=10, DESC & ASC) over 65,536 rows.
func BenchmarkSOTAV2TopKI64(b *testing.B) {
	const (
		rows = 65536
		topK = 10
	)
	scores := make([]int64, rows)
	x := uint64(0xcafebabefeedface)
	for r := range rows {
		x = HashMix64(x + 1)
		scores[r] = int64(x)
	}

	prog := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkTopKI64,
	}
	if _, err := VerifyIR(&prog); err != nil {
		b.Fatal(err)
	}

	for _, mode := range []struct {
		name string
		asc  bool
	}{
		{"K=10/DESC", false},
		{"K=10/ASC", true},
	} {
		var in EvalInput
		in.RowCount = rows
		in.Cols[0] = scores
		in.TopK = topK
		in.TopKMinMode = mode.asc
		in.OutTopKIdx = make([]int32, topK)
		in.OutTopKI64Score = make([]int64, topK)

		// Verify cutoff parity against sorted reference.
		sorted := slices.Clone(scores)
		slices.Sort(sorted)
		var wantCutoff int64
		if mode.asc {
			wantCutoff = sorted[topK-1]
		} else {
			wantCutoff = sorted[rows-topK]
		}
		var check EvalResult
		if err := EvalInterpreted(&prog, &in, &check); err != nil {
			b.Fatal(err)
		}
		if check.Count != topK || !check.HasTopKCutoff || check.TopKCutoffI64 != wantCutoff {
			b.Fatalf("%s parity mismatch: got=%+v wantCutoff=%d", mode.name, check, wantCutoff)
		}

		b.Run(mode.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(rows * 8)
			for b.Loop() {
				var res EvalResult
				if err := EvalInterpreted(&prog, &in, &res); err != nil {
					b.Fatal(err)
				}
				benchSOTAV2SinkI64 = res.TopKCutoffI64
				benchSOTAV2SinkU64 = res.Count
			}
		})
	}
}
