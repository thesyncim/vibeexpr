package exprjit

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/thesyncim/vibeexpr/jsonb"
)

func buildBenchRLE(n, avgRun int) ([]int64, RLECol) {
	rng := rand.New(rand.NewSource(101))
	dense := make([]int64, n)
	var vals []int64
	var lens []uint32
	for pos := 0; pos < n; {
		rl := avgRun
		if pos+rl > n {
			rl = n - pos
		}
		v := rng.Int63n(10000) - 5000
		vals = append(vals, v)
		lens = append(lens, uint32(rl))
		for i := range rl {
			dense[pos+i] = v
		}
		pos += rl
	}
	return dense, RLECol{Values: vals, RunLens: lens, TotalRows: n}
}

func BenchmarkWaveC_RLEAgg(b *testing.B) {
	const n = 1_000_000
	dense, rle100 := buildBenchRLE(n, 100)
	_, rle1000 := buildBenchRLE(n, 1000)

	b.Run("RLE_run100", func(b *testing.B) {
		b.SetBytes(int64(n * 8))
		b.ReportAllocs()
		var sink EvalResult
		for b.Loop() {
			res, _, err := EvalRLEAgg(rle100, nil)
			if err != nil {
				b.Fatal(err)
			}
			sink = res
		}
		_ = sink
	})

	b.Run("RLE_run1000", func(b *testing.B) {
		b.SetBytes(int64(n * 8))
		b.ReportAllocs()
		var sink EvalResult
		for b.Loop() {
			res, _, err := EvalRLEAgg(rle1000, nil)
			if err != nil {
				b.Fatal(err)
			}
			sink = res
		}
		_ = sink
	})

	b.Run("Dense_int64_scan", func(b *testing.B) {
		b.SetBytes(int64(n * 8))
		b.ReportAllocs()
		var sink EvalResult
		for b.Loop() {
			var res EvalResult
			if len(dense) > 0 {
				mn, mx := dense[0], dense[0]
				var sum int64
				for _, v := range dense {
					sum += v
					if v < mn {
						mn = v
					}
					if v > mx {
						mx = v
					}
				}
				res = EvalResult{Count: uint64(len(dense)), Sum: sum, Min: mn, Max: mx, HasMin: true}
			}
			sink = res
		}
		_ = sink
	})
}

func BenchmarkWaveC_ByteSliceRange(b *testing.B) {
	const n = 1_000_000
	const signBit = uint64(1) << 63
	rng := rand.New(rand.NewSource(202))
	dense := make([]int64, n)
	for i := range n {
		dense[i] = int64(rng.Uint64())
	}
	bs := EncodeByteSliceInt64(dense)
	// Selective range covering 1/256 (~0.39%) of MSB space so MSB alone decides >99% of rows.
	loU := uint64(0x05) << 56
	hiU := (uint64(0x05) << 56) | 0x00FF_FFFF_FFFF_FFFF
	loI64 := int64(loU ^ signBit)
	hiI64 := int64(hiU ^ signBit)
	outMask := make([]uint64, (n+63)>>6)

	b.Run("ByteSlice_MSB_EarlyExit", func(b *testing.B) {
		b.SetBytes(int64(n * 8))
		b.ReportAllocs()
		var total uint64
		for b.Loop() {
			cnt, err := EvalByteSliceRange(bs, loU, hiU, true, true, outMask)
			if err != nil {
				b.Fatal(err)
			}
			total = cnt
		}
		_ = total
	})

	b.Run("Dense_int64_scan", func(b *testing.B) {
		b.SetBytes(int64(n * 8))
		b.ReportAllocs()
		var total uint64
		for b.Loop() {
			clear(outMask)
			var cnt uint64
			for r, v := range dense {
				if v >= loI64 && v <= hiI64 {
					outMask[r>>6] |= uint64(1) << (uint(r) & 63)
					cnt++
				}
			}
			total = cnt
		}
		_ = total
	})
}

func decodeFSSTInto(dst []byte, col FSSTCol, row int) []byte {
	t := col.Table
	comp := col.Data[col.Offsets[row]:col.Offsets[row+1]]
	dst = dst[:0]
	var symBuf [8]byte
	for i := 0; i < len(comp); i++ {
		code := comp[i]
		if code == FSSTEscapeCode {
			i++
			dst = append(dst, comp[i])
			continue
		}
		l := int(t.Lens[code])
		binary.LittleEndian.PutUint64(symBuf[:], t.Syms[code])
		dst = append(dst, symBuf[:l]...)
	}
	return dst
}

func BenchmarkWaveC_FSSTMatch(b *testing.B) {
	const n = 262_144
	tbl := makeTestFSSTTable()
	templates := []string{
		"https://api.example.com/v1/users/1",
		"https://api.example.com/v1/orders/2",
		"http://example.com/status",
		"https://api.example.com/v1/users/2",
		"error",
		"ok",
	}
	rows := make([][]byte, n)
	var rawBytes int64
	for i := range n {
		s := []byte(templates[i%len(templates)])
		rows[i] = s
		rawBytes += int64(len(s))
	}
	col := EncodeFSST(tbl, rows)
	eqPat := CompileFSSTPattern(tbl, []byte("https://api.example.com/v1/users/1"))
	pfxPat := CompileFSSTPattern(tbl, []byte("https://api.example.com/v1/users/"))

	b.Run("Direct_Compressed_Eq", func(b *testing.B) {
		b.SetBytes(rawBytes)
		b.ReportAllocs()
		var hits int
		for b.Loop() {
			hits = 0
			for r := range n {
				if evalFSSTMatch(col, eqPat, r, false) {
					hits++
				}
			}
		}
		_ = hits
	})

	b.Run("Decompress_Then_Eq", func(b *testing.B) {
		b.SetBytes(rawBytes)
		b.ReportAllocs()
		var buf [128]byte
		var hits int
		for b.Loop() {
			hits = 0
			for r := range n {
				if bytes.Equal(decodeFSSTInto(buf[:0], col, r), eqPat.Literal) {
					hits++
				}
			}
		}
		_ = hits
	})

	b.Run("Direct_Compressed_Prefix", func(b *testing.B) {
		b.SetBytes(rawBytes)
		b.ReportAllocs()
		var hits int
		for b.Loop() {
			hits = 0
			for r := range n {
				if evalFSSTMatch(col, pfxPat, r, true) {
					hits++
				}
			}
		}
		_ = hits
	})

	b.Run("Decompress_Then_Prefix", func(b *testing.B) {
		b.SetBytes(rawBytes)
		b.ReportAllocs()
		var buf [128]byte
		var hits int
		for b.Loop() {
			hits = 0
			for r := range n {
				if bytes.HasPrefix(decodeFSSTInto(buf[:0], col, r), pfxPat.Literal) {
					hits++
				}
			}
		}
		_ = hits
	})
}

func BenchmarkWaveC_JSONBGetI64(b *testing.B) {
	const n = 100_000
	offsets := make([]uint32, n+1)
	data := make([]byte, 0, n*128)
	for i := range n {
		offsets[i] = uint32(len(data))
		doc := fmt.Sprintf(`{"alpha":1,"beta":2,"delta":%d,"gamma":4,"lambda":5,"omega":6,"price":%d,"qty":%d,"region":"us","status":"ok"}`, i, (i%500)+10, (i%10)+1)
		var err error
		data, err = jsonb.Encode(data, []byte(doc))
		if err != nil {
			b.Fatal(err)
		}
	}
	offsets[n] = uint32(len(data))
	col := JSONBCol{Data: data, Offsets: offsets}
	hitKey := []byte("price")
	missKey := []byte("missing_key")
	colBytes := int64(len(data))

	b.Run("Hit_Key", func(b *testing.B) {
		b.SetBytes(colBytes)
		b.ReportAllocs()
		var sum int64
		for b.Loop() {
			sum = 0
			for r := range n {
				if v, ok := evalJSONBGetI64(col, r, hitKey); ok {
					sum += v
				}
			}
		}
		_ = sum
	})

	b.Run("Miss_Key", func(b *testing.B) {
		b.SetBytes(colBytes)
		b.ReportAllocs()
		var hits int
		for b.Loop() {
			hits = 0
			for r := range n {
				if _, ok := evalJSONBGetI64(col, r, missKey); ok {
					hits++
				}
			}
		}
		_ = hits
	})

	prog := Program{
		Nodes:      []Node{{Op: OpJSONBGetI64, Col: 0, A: -1, B: -1, C: -1, Imm: 0}},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	var in EvalInput
	in.RowCount = n
	in.JSONBCols[0] = col
	in.JSONBKeys[0] = hitKey

	b.Run("Interp_OpJSONBGetI64", func(b *testing.B) {
		b.SetBytes(colBytes)
		b.ReportAllocs()
		var res EvalResult
		for b.Loop() {
			res = EvalResult{}
			if err := EvalInterpreted(&prog, &in, &res); err != nil {
				b.Fatal(err)
			}
		}
		if res.Sum == math.MinInt64 {
			b.Log(res.Sum)
		}
	})
}
