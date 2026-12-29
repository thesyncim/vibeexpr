package exprjit

import (
	"encoding/binary"
	"errors"

	"github.com/thesyncim/vibekit/crc32c"
)

const (
	// IRWireMagic identifies an EJI1 portable verified exprjit IR frame.
	IRWireMagic = "EJI1"
	// IRWireVersion is the canonical EJI1 wire format version.
	IRWireVersion uint8 = 1

	irWireHeaderLen = 20
	irWireCRCLen    = 4

	irPresCol      uint8 = 1 << 0
	irPresA        uint8 = 1 << 1
	irPresB        uint8 = 1 << 2
	irPresC        uint8 = 1 << 3
	irPresImm      uint8 = 1 << 4
	irPresMask     uint8 = 1 << 5
	irPresReserved uint8 = 0xC0

	irFlagHasAggs           uint8 = 1 << 0
	irFlagHasGroupCol2      uint8 = 1 << 1
	irFlagFloatFast         uint8 = 1 << 2
	irFlagFloatReproducible uint8 = 1 << 3
	irFlagsValid                  = irFlagHasAggs | irFlagHasGroupCol2 | irFlagFloatFast | irFlagFloatReproducible
)

var (
	// ErrIRWireCorrupt reports a magic, version, flag, CRC32C, truncation,
	// trailing-byte, or node-decoding violation in an EJI1 frame.
	ErrIRWireCorrupt = errors.New("exprjit: corrupt EJI1 IR frame")
	// ErrIRWireBufferTooSmall reports a caller-provided node slice shorter than NodeCount.
	ErrIRWireBufferTooSmall = errors.New("exprjit: EJI1 node buffer too small")
	// ErrIRWireAggBufferTooSmall reports a caller-provided agg slice shorter than AggCount.
	ErrIRWireAggBufferTooSmall = errors.New("exprjit: EJI1 agg buffer too small")
)

func irZigZagEncode(v int64) uint64 {
	return (uint64(v) << 1) ^ uint64(v>>63)
}

func irZigZagDecode(u uint64) int64 {
	return int64((u >> 1) ^ -(u & 1))
}

// EncodeIRFrame packs prog into a compact, Castagnoli CRC32C-authenticated EJI1
// binary frame appended to dst[:0]. Typical 4–8 node DAGs encode to 32–96 bytes.
//
// Warm calls allocate 0 B/op, 0 allocs/op when dst has sufficient capacity.
func EncodeIRFrame(dst []byte, prog *Program) ([]byte, error) {
	if err := prog.verify(nil, false); err != nil {
		return dst[:0], err
	}
	nodeCount := len(prog.Nodes)

	// Reserve header; append variable-length encoded nodes directly.
	if cap(dst) < irWireHeaderLen {
		dst = make([]byte, irWireHeaderLen, max(2*cap(dst), irWireHeaderLen))
	} else {
		dst = dst[:irWireHeaderLen]
	}
	var tmp [binary.MaxVarintLen64]byte
	for i := range nodeCount {
		n := &prog.Nodes[i]
		var pres uint8
		if n.Col != 0 {
			pres |= irPresCol
		}
		if n.A != -1 {
			if n.A < 0 || n.A >= int32(nodeCount) {
				return dst[:0], ErrInvalidIR
			}
			pres |= irPresA
		}
		if n.B != -1 {
			if n.B < 0 || n.B >= int32(nodeCount) {
				return dst[:0], ErrInvalidIR
			}
			pres |= irPresB
		}
		if n.C != -1 {
			if n.C < 0 || n.C >= int32(nodeCount) {
				return dst[:0], ErrInvalidIR
			}
			pres |= irPresC
		}
		if n.Imm != 0 {
			pres |= irPresImm
		}
		if n.Mask != 0 {
			pres |= irPresMask
		}
		dst = append(dst, byte(n.Op), pres)
		if pres&irPresCol != 0 {
			dst = append(dst, n.Col)
		}
		if pres&irPresA != 0 {
			dst = append(dst, byte(n.A))
		}
		if pres&irPresB != 0 {
			dst = append(dst, byte(n.B))
		}
		if pres&irPresC != 0 {
			dst = append(dst, byte(n.C))
		}
		if pres&irPresImm != 0 {
			k := binary.PutUvarint(tmp[:], irZigZagEncode(n.Imm))
			dst = append(dst, tmp[:k]...)
		}
		if pres&irPresMask != 0 {
			k := binary.PutUvarint(tmp[:], n.Mask)
			dst = append(dst, tmp[:k]...)
		}
	}

	var flags uint8
	switch prog.FloatMode {
	case FloatStrict:
	case FloatFast:
		flags |= irFlagFloatFast
	case FloatReproducible:
		flags |= irFlagFloatReproducible
	default:
		return dst[:0], ErrInvalidIR
	}
	if len(prog.Aggs) > 0 {
		if len(prog.Aggs) > MaxAggs {
			return dst[:0], ErrInvalidIR
		}
		flags |= irFlagHasAggs
		dst = append(dst, byte(len(prog.Aggs)))
		for _, a := range prog.Aggs {
			dst = append(dst, byte(a.Op), byte(int8(a.ValueNode)))
		}
	}
	if prog.HasGroupCol2 {
		flags |= irFlagHasGroupCol2
		dst = append(dst, byte(prog.GroupCol2))
	}

	bodyLen := len(dst) - irWireHeaderLen
	copy(dst[:4], IRWireMagic)
	dst[4] = IRWireVersion
	dst[5] = flags
	dst[6] = byte(prog.NumCols)
	dst[7] = byte(prog.Sink)
	dst[8] = byte(nodeCount)
	dst[9] = byte(int8(prog.FilterNode))
	dst[10] = byte(int8(prog.ValueNode))
	dst[11] = byte(int8(prog.GroupCol))
	binary.LittleEndian.PutUint32(dst[12:16], uint32(prog.MaxGroups))
	binary.LittleEndian.PutUint32(dst[16:20], uint32(bodyLen))

	sum := crc32c.Checksum(dst)
	return binary.LittleEndian.AppendUint32(dst, sum), nil
}

// DecodeIRFrameInto validates an EJI1 frame (magic, version, reserved flags,
// exact length, Castagnoli CRC32C, and strict node decoding) into nodes[:n]
// and ALWAYS runs full metadata-driven DAG/type verification fail-closed
// before returning.
//
// Warm calls allocate 0 B/op, 0 allocs/op when len(nodes) >= NodeCount and the
// frame has no multi-aggregate spec. For zero-alloc decoding of multi-aggregate
// frames, use DecodeIRFrameAllInto with a caller-owned AggSpec slice.
// Callers executing native machine code via CodeCache.Compile receive a second
// independent VerifyIR + instruction verifier gate before executable mmap.
func DecodeIRFrameInto(raw []byte, nodes []Node) (VerifiedProgram, error) {
	return DecodeIRFrameAllInto(raw, nodes, nil)
}

// DecodeIRFrameAllInto validates and decodes an EJI1 frame into caller-owned
// nodes and aggs slices with 0 B/op, 0 allocs/op on warm paths.
// If aggs is non-nil and shorter than the frame's aggregate count, it returns
// ErrIRWireAggBufferTooSmall; if aggs is nil, a slice is allocated only when
// the frame contains aggregates.
func DecodeIRFrameAllInto(raw []byte, nodes []Node, aggs []AggSpec) (VerifiedProgram, error) {
	if len(raw) < irWireHeaderLen+irWireCRCLen {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}
	if string(raw[:4]) != IRWireMagic {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}
	flags := raw[5]
	if raw[4] != IRWireVersion || (flags&^irFlagsValid) != 0 {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}
	fmBits := flags & (irFlagFloatFast | irFlagFloatReproducible)
	if fmBits == (irFlagFloatFast | irFlagFloatReproducible) {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}
	floatMode := FloatStrict
	if fmBits == irFlagFloatFast {
		floatMode = FloatFast
	} else if fmBits == irFlagFloatReproducible {
		floatMode = FloatReproducible
	}
	crcOff := len(raw) - irWireCRCLen
	if crc32c.Checksum(raw[:crcOff]) != binary.LittleEndian.Uint32(raw[crcOff:]) {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}

	numCols := int(raw[6])
	sink := SinkKind(raw[7])
	nodeCount := int(raw[8])
	filterNode := int(int8(raw[9]))
	valueNode := int(int8(raw[10]))
	groupCol := int(int8(raw[11]))
	maxGroupsU := binary.LittleEndian.Uint32(raw[12:16])
	bodyLen := uint64(binary.LittleEndian.Uint32(raw[16:20]))

	if uint64(irWireHeaderLen)+bodyLen+uint64(irWireCRCLen) != uint64(len(raw)) {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}
	if nodeCount <= 0 || nodeCount > MaxOps || maxGroupsU > MaxGroups {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}
	if len(nodes) < nodeCount {
		return VerifiedProgram{}, ErrIRWireBufferTooSmall
	}

	body := raw[irWireHeaderLen:crcOff]
	pos := 0
	for i := range nodeCount {
		if pos+2 > len(body) {
			return VerifiedProgram{}, ErrIRWireCorrupt
		}
		op := Op(body[pos])
		pres := body[pos+1]
		pos += 2
		if pres&irPresReserved != 0 {
			return VerifiedProgram{}, ErrIRWireCorrupt
		}
		n := Node{Op: op, A: -1, B: -1, C: -1}
		if pres&irPresCol != 0 {
			if pos >= len(body) {
				return VerifiedProgram{}, ErrIRWireCorrupt
			}
			n.Col = body[pos]
			pos++
		}
		if pres&irPresA != 0 {
			if pos >= len(body) {
				return VerifiedProgram{}, ErrIRWireCorrupt
			}
			n.A = int32(body[pos])
			pos++
		}
		if pres&irPresB != 0 {
			if pos >= len(body) {
				return VerifiedProgram{}, ErrIRWireCorrupt
			}
			n.B = int32(body[pos])
			pos++
		}
		if pres&irPresC != 0 {
			if pos >= len(body) {
				return VerifiedProgram{}, ErrIRWireCorrupt
			}
			n.C = int32(body[pos])
			pos++
		}
		if pres&irPresImm != 0 {
			u, k := binary.Uvarint(body[pos:])
			if k <= 0 {
				return VerifiedProgram{}, ErrIRWireCorrupt
			}
			n.Imm = irZigZagDecode(u)
			pos += k
		}
		if pres&irPresMask != 0 {
			u, k := binary.Uvarint(body[pos:])
			if k <= 0 {
				return VerifiedProgram{}, ErrIRWireCorrupt
			}
			n.Mask = u
			pos += k
		}
		nodes[i] = n
	}
	var outAggs []AggSpec
	if flags&irFlagHasAggs != 0 {
		if pos >= len(body) {
			return VerifiedProgram{}, ErrIRWireCorrupt
		}
		aggCount := int(body[pos])
		pos++
		if aggCount <= 0 || aggCount > MaxAggs || pos+aggCount*2 > len(body) {
			return VerifiedProgram{}, ErrIRWireCorrupt
		}
		if aggs != nil {
			if len(aggs) < aggCount {
				return VerifiedProgram{}, ErrIRWireAggBufferTooSmall
			}
			outAggs = aggs[:aggCount]
		} else {
			outAggs = make([]AggSpec, aggCount)
		}
		for i := range aggCount {
			outAggs[i] = AggSpec{
				Op:        AggOp(body[pos]),
				ValueNode: int32(int8(body[pos+1])),
			}
			pos += 2
		}
	}
	var hasGroupCol2 bool
	var groupCol2 int
	if flags&irFlagHasGroupCol2 != 0 {
		if pos >= len(body) {
			return VerifiedProgram{}, ErrIRWireCorrupt
		}
		hasGroupCol2 = true
		groupCol2 = int(body[pos])
		pos++
	}
	if pos != len(body) {
		return VerifiedProgram{}, ErrIRWireCorrupt
	}

	prog := Program{
		Nodes:        nodes[:nodeCount],
		NumCols:      numCols,
		FilterNode:   filterNode,
		ValueNode:    valueNode,
		GroupCol:     groupCol,
		GroupCol2:    groupCol2,
		HasGroupCol2: hasGroupCol2,
		MaxGroups:    int(maxGroupsU),
		Sink:         sink,
		FloatMode:    floatMode,
		Aggs:         outAggs,
	}
	var vp VerifiedProgram
	if err := prog.verify(&vp, false); err != nil {
		return VerifiedProgram{}, err
	}
	vp.Program = prog
	vp.FP = prog.Fingerprint()
	return vp, nil
}
