package exprjit

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"github.com/thesyncim/vibekit/fastconv"
)

// WireColSpec describes one projected column emitted in PostgreSQL v3 binary
// DataRow ('D') format by EvalWireBinaryFallback or CompileWireBinary.
// Supported kinds: WireColInt64, WireColInt4, WireColInt2, WireColFloat64,
// WireColBool, WireColBoolText, WireColInt64Text, WireColTimestamp64,
// WireColUUID16, WireColUUID16Biased, WireColStrView16.
type WireColSpec struct {
	Kind   PipelineWireColKind
	ColIdx int // index into WireBinaryInput column arrays (0..MaxCols-1)
}

// WireBinaryInput supplies borrowed columnar buffers, optional LSB-first
// 64-bit NULL bitmaps (1 = SQL NULL), optional selection indices, destination
// output slice, and optional backing arena(s) for out-of-line StringView16 values.
type WireBinaryInput struct {
	RowCount   int
	Cols       [MaxCols][]int64
	UUIDLoCols [MaxCols][]int64
	F64Cols    [MaxCols][]float64
	StrCols    [MaxCols][]StringView16
	StrArenas  [MaxCols][]byte // optional per-column arena; falls back to Arena when empty
	ColNulls   [MaxCols][]uint64
	SelIndices []uint32 // optional; when non-empty, emits len(SelIndices) rows
	Out        []byte   // destination buffer; returns ErrBounds if insufficient
	Arena      []byte   // shared backing arena for out-of-line StringView16 descriptors
}

// WireBinaryPlan holds immutable validated metadata for a compiled binary
// PGv3 DataRow ('D') encoder.
type WireBinaryPlan struct {
	specs     []WireColSpec
	numCols   uint16
	fixedOnly bool
	minRow    uint64
	maxRow    uint64
}

// NumCols returns the number of projected columns per DataRow frame.
func (p WireBinaryPlan) NumCols() int { return int(p.numCols) }

// FixedWidthOnly reports whether every projected column has fixed binary width
// (WireColInt64, WireColFloat64, or WireColBool) and is eligible for native
// ARM64/AMD64 DataRow codegen.
func (p WireBinaryPlan) FixedWidthOnly() bool { return p.fixedOnly }

// MaxRowBytes returns the non-NULL byte size of one DataRow frame when
// FixedWidthOnly is true (0 otherwise).
func (p WireBinaryPlan) MaxRowBytes() uint64 { return p.maxRow }

// compileWireBinaryHook allows platform execution files (exec_unix.go /
// exec_windows.go) to plug in verified W^X native code execution without
// introducing unsafe imports into pipeline_wire_native.go.
var compileWireBinaryHook func(specs []WireColSpec) (emit func(in *WireBinaryInput) (int, error), closeFn func() error, err error)

// CompiledWireBinary is an opaque handle to a validated PostgreSQL v3 binary
// DataRow ('D') encoder backed either by verified native machine code (when
// installed via compileWireBinaryHook) or EvalWireBinaryFallback.
type CompiledWireBinary struct {
	plan       WireBinaryPlan
	mu         sync.RWMutex
	nativeEmit func(in *WireBinaryInput) (int, error)
	closeFn    func() error
	isNative   bool
	closed     atomic.Bool
}

func validateWireBinarySpecs(specs []WireColSpec) (WireBinaryPlan, error) {
	if len(specs) == 0 || len(specs) > math.MaxUint16 {
		return WireBinaryPlan{}, fmt.Errorf("%w: wire column count %d out of [1,%d]", ErrInvalidIR, len(specs), math.MaxUint16)
	}
	cp := make([]WireColSpec, len(specs))
	fixedOnly := true
	minRow := uint64(7)
	var maxRow uint64 = 7
	for i, s := range specs {
		if s.ColIdx < 0 || s.ColIdx >= MaxCols {
			return WireBinaryPlan{}, fmt.Errorf("%w: wire col[%d].ColIdx %d out of [0,%d)", ErrInvalidIR, i, s.ColIdx, MaxCols)
		}
		minRow += 4 // NULL encodes as 4-byte int32(-1)
		switch s.Kind {
		case WireColInt64, WireColFloat64, WireColTimestamp64:
			maxRow += 12 // 4-byte length (8) + 8-byte BE payload
		case WireColInt4:
			maxRow += 8 // 4-byte length (4) + 4-byte BE payload
		case WireColInt2:
			maxRow += 6 // 4-byte length (2) + 2-byte BE payload
		case WireColBool, WireColBoolText:
			maxRow += 5 // 4-byte length (1) + 1-byte payload
		case WireColUUID16, WireColUUID16Biased:
			maxRow += 20 // 4-byte length (16) + 16-byte BE UUID payload
		case WireColStrView16, WireColInt64Text:
			fixedOnly = false
		default:
			return WireBinaryPlan{}, fmt.Errorf("%w: wire col[%d] unsupported kind %d", ErrInvalidIR, i, s.Kind)
		}
		cp[i] = s
	}
	if !fixedOnly {
		maxRow = 0
	}
	return WireBinaryPlan{
		specs:     cp,
		numCols:   uint16(len(cp)),
		fixedOnly: fixedOnly,
		minRow:    minRow,
		maxRow:    maxRow,
	}, nil
}

// CompileWireBinary validates specs and returns a reusable binary PGv3 DataRow
// encoder. If compileWireBinaryHook is set and specs are eligible for native
// codegen, it delegates to the hook; otherwise it falls back cleanly to
// EvalWireBinaryFallback.
func CompileWireBinary(specs []WireColSpec) (*CompiledWireBinary, error) {
	plan, err := validateWireBinarySpecs(specs)
	if err != nil {
		return nil, err
	}
	if compileWireBinaryHook != nil && len(plan.specs) <= MaxCols {
		emitFn, closeFn, err := compileWireBinaryHook(plan.specs)
		if err == nil && emitFn != nil {
			return &CompiledWireBinary{
				plan:       plan,
				nativeEmit: emitFn,
				closeFn:    closeFn,
				isNative:   true,
			}, nil
		}
	}
	return &CompiledWireBinary{
		plan: plan,
	}, nil
}

// Plan returns a copy-safe summary of the encoder's validated plan metadata.
func (c *CompiledWireBinary) Plan() WireBinaryPlan {
	if c == nil {
		return WireBinaryPlan{}
	}
	return c.plan
}

// IsNative reports whether c executes verified native machine code.
func (c *CompiledWireBinary) IsNative() bool {
	if c == nil || c.closed.Load() {
		return false
	}
	c.mu.RLock()
	native := c.isNative
	c.mu.RUnlock()
	return native
}

// Emit writes PGv3 binary DataRow ('D') frames for in into in.Out and returns
// the exact number of bytes written. Returns ErrCacheClosed once c has been
// closed, or ErrBounds if in.Out is too small or any input slice / selection
// index / arena descriptor is out of bounds.
func (c *CompiledWireBinary) Emit(in *WireBinaryInput) (int, error) {
	if c == nil {
		return 0, ErrBounds
	}
	if c.closed.Load() {
		recordExecUseAfterClose()
		return 0, ErrCacheClosed
	}
	c.mu.RLock()
	if c.closed.Load() {
		c.mu.RUnlock()
		recordExecUseAfterClose()
		return 0, ErrCacheClosed
	}
	emitFn := c.nativeEmit
	if emitFn != nil {
		n, err := emitFn(in)
		c.mu.RUnlock()
		return n, err
	}
	c.mu.RUnlock()
	return EvalWireBinaryFallback(c.plan.specs, in)
}

// Close releases any native executable resources owned by c. Safe to call
// multiple times or on a nil receiver.
func (c *CompiledWireBinary) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	if !c.closed.CompareAndSwap(false, true) {
		c.mu.Unlock()
		return nil
	}
	fn := c.closeFn
	c.closeFn = nil
	c.nativeEmit = nil
	c.isNative = false
	c.mu.Unlock()
	if fn != nil {
		return fn()
	}
	return nil
}

// EvalWireBinaryFallback encodes rows into PostgreSQL v3 binary DataRow ('D')
// frames inside in.Out with zero heap allocations on warm calls and strict
// bounds checks (returning ErrBounds if in.Out or any input buffer/arena
// descriptor is insufficient or out of bounds).
func EvalWireBinaryFallback(specs []WireColSpec, in *WireBinaryInput) (written int, err error) {
	if len(specs) == 0 || len(specs) > math.MaxUint16 {
		return 0, ErrInvalidIR
	}
	if in == nil || in.RowCount < 0 {
		return 0, ErrBounds
	}
	rowCount := in.RowCount
	selCount := len(in.SelIndices)
	useSel := selCount > 0
	loopCount := rowCount
	if useSel {
		loopCount = selCount
	}

	// Validate specs upfront (fail-closed even on empty batches).
	needWords := 0
	if rowCount > 0 {
		needWords = (rowCount + 63) >> 6
	}
	for i := range specs {
		sc := specs[i]
		c := sc.ColIdx
		if c < 0 || c >= MaxCols {
			return 0, ErrInvalidIR
		}
		switch sc.Kind {
		case WireColInt64, WireColInt4, WireColInt2, WireColBool,
			WireColInt64Text, WireColBoolText, WireColTimestamp64:
			if rowCount > 0 && len(in.Cols[c]) < rowCount {
				return 0, ErrBounds
			}
		case WireColUUID16, WireColUUID16Biased:
			if rowCount > 0 && (len(in.Cols[c]) < rowCount || len(in.UUIDLoCols[c]) < rowCount) {
				return 0, ErrBounds
			}
		case WireColFloat64:
			if rowCount > 0 && len(in.F64Cols[c]) < rowCount {
				return 0, ErrBounds
			}
		case WireColStrView16:
			if rowCount > 0 && len(in.StrCols[c]) < rowCount {
				return 0, ErrBounds
			}
		default:
			return 0, ErrInvalidIR
		}
		if rowCount > 0 && len(in.ColNulls[c]) > 0 && len(in.ColNulls[c]) < needWords {
			return 0, ErrBounds
		}
	}

	if loopCount == 0 {
		return 0, nil
	}
	if rowCount == 0 {
		// SelIndices is non-empty but RowCount is 0 -> selection OOB.
		return 0, ErrBounds
	}

	out := in.Out
	outCap := uint64(len(out))
	arena := in.Arena
	numCols := uint16(len(specs))
	pos := 0

	for i := 0; i < loopCount; i++ {
		var r int
		if useSel {
			raw := in.SelIndices[i]
			if uint64(raw) >= uint64(rowCount) {
				return pos, ErrBounds
			}
			r = int(raw)
		} else {
			r = i
		}
		wordIdx := r >> 6
		bitMask := uint64(1) << (uint(r) & 63)

		// Pass 1: compute exact row byte length with overflow-safe checks.
		var numBuf [24]byte
		rowBytes := uint64(7) // 'D' + int32BE len + int16BE ncols
		for j := range specs {
			sc := specs[j]
			c := sc.ColIdx
			nulls := in.ColNulls[c]
			if len(nulls) > 0 && (nulls[wordIdx]&bitMask) != 0 {
				if rowBytes > uint64(math.MaxUint32)-4 {
					return pos, ErrBounds
				}
				rowBytes += 4
				continue
			}
			switch sc.Kind {
			case WireColInt64, WireColFloat64, WireColTimestamp64:
				if rowBytes > uint64(math.MaxUint32)-12 {
					return pos, ErrBounds
				}
				rowBytes += 12
			case WireColInt4:
				if rowBytes > uint64(math.MaxUint32)-8 {
					return pos, ErrBounds
				}
				rowBytes += 8
			case WireColInt2:
				if rowBytes > uint64(math.MaxUint32)-6 {
					return pos, ErrBounds
				}
				rowBytes += 6
			case WireColBool, WireColBoolText:
				if rowBytes > uint64(math.MaxUint32)-5 {
					return pos, ErrBounds
				}
				rowBytes += 5
			case WireColInt64Text:
				s := fastconv.AppendInt64(numBuf[:0], in.Cols[c][r])
				need := uint64(4 + len(s))
				if rowBytes > uint64(math.MaxUint32)-need {
					return pos, ErrBounds
				}
				rowBytes += need
			case WireColUUID16, WireColUUID16Biased:
				if rowBytes > uint64(math.MaxUint32)-20 {
					return pos, ErrBounds
				}
				rowBytes += 20
			case WireColStrView16:
				v := in.StrCols[c][r]
				sLen := uint64(v.Len)
				if sLen > StringView16MaxInline {
					colArena := in.StrArenas[c]
					if len(colArena) == 0 {
						colArena = arena
					}
					caLen := uint64(len(colArena))
					if v.Tail > caLen || sLen > caLen-v.Tail {
						return pos, ErrBounds
					}
				}
				if sLen > math.MaxUint32-4 || rowBytes > uint64(math.MaxUint32)-(4+sLen) {
					return pos, ErrBounds
				}
				rowBytes += 4 + sLen
			}
		}

		// Strict exact-fit bounds check before writing any byte of this row.
		if uint64(pos) > outCap || rowBytes > outCap-uint64(pos) {
			return pos, ErrBounds
		}

		// Pass 2: emit PGv3 DataRow ('D') header and binary column payloads.
		out[pos] = 'D'
		binary.BigEndian.PutUint32(out[pos+1:pos+5], uint32(rowBytes-1))
		binary.BigEndian.PutUint16(out[pos+5:pos+7], numCols)
		pos += 7

		for j := range specs {
			sc := specs[j]
			c := sc.ColIdx
			nulls := in.ColNulls[c]
			if len(nulls) > 0 && (nulls[wordIdx]&bitMask) != 0 {
				out[pos] = 0xff
				out[pos+1] = 0xff
				out[pos+2] = 0xff
				out[pos+3] = 0xff
				pos += 4
				continue
			}
			switch sc.Kind {
			case WireColInt64:
				v := uint64(in.Cols[c][r])
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 8
				binary.BigEndian.PutUint64(out[pos+4:pos+12], v)
				pos += 12
			case WireColInt4:
				v := uint32(int32(in.Cols[c][r]))
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 4
				binary.BigEndian.PutUint32(out[pos+4:pos+8], v)
				pos += 8
			case WireColInt2:
				v := uint16(int16(in.Cols[c][r]))
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 2
				binary.BigEndian.PutUint16(out[pos+4:pos+6], v)
				pos += 6
			case WireColFloat64:
				u := math.Float64bits(in.F64Cols[c][r])
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 8
				binary.BigEndian.PutUint64(out[pos+4:pos+12], u)
				pos += 12
			case WireColBool:
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 1
				if in.Cols[c][r] != 0 {
					out[pos+4] = 1
				} else {
					out[pos+4] = 0
				}
				pos += 5
			case WireColBoolText:
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 1
				if in.Cols[c][r] != 0 {
					out[pos+4] = 't'
				} else {
					out[pos+4] = 'f'
				}
				pos += 5
			case WireColTimestamp64:
				v := uint64(in.Cols[c][r] - PGEpochUnixMicros)
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 8
				binary.BigEndian.PutUint64(out[pos+4:pos+12], v)
				pos += 12
			case WireColInt64Text:
				s := fastconv.AppendInt64(numBuf[:0], in.Cols[c][r])
				binary.BigEndian.PutUint32(out[pos:pos+4], uint32(len(s)))
				copy(out[pos+4:pos+4+len(s)], s)
				pos += 4 + len(s)
			case WireColUUID16, WireColUUID16Biased:
				hi := uint64(in.Cols[c][r])
				lo := uint64(in.UUIDLoCols[c][r])
				if sc.Kind == WireColUUID16Biased {
					hi ^= uint64(1) << 63
					lo ^= uint64(1) << 63
				}
				out[pos] = 0
				out[pos+1] = 0
				out[pos+2] = 0
				out[pos+3] = 16
				binary.BigEndian.PutUint64(out[pos+4:pos+12], hi)
				binary.BigEndian.PutUint64(out[pos+12:pos+20], lo)
				pos += 20
			case WireColStrView16:
				colArena := in.StrArenas[c]
				if len(colArena) == 0 {
					colArena = arena
				}
				var err error
				pos, err = appendPGStrView16Into(out, pos, in.StrCols[c][r], colArena)
				if err != nil {
					return pos, err
				}
			}
		}
	}

	return pos, nil
}
