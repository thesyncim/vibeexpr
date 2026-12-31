package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

func TestWave7WireNoNullParityAndOOB(t *testing.T) {
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColFloat64, ColIdx: 1},
		{Kind: WireColBool, ColIdx: 2},
	}
	words, _, err := EmitARM64WireBinaryNoNull(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinaryNoNull: %v", err)
	}
	xCode, err := EmitAMD64WireBinaryNoNull(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinaryNoNull: %v", err)
	}
	rowBytes := int(fixedWireRowBytes(specs))

	for _, rows := range []int{0, 1, 2, 3, 17, 256} {
		for _, useSel := range []bool{false, true} {
			if rows == 0 && useSel {
				continue
			}
			_, wi := makeWireFixedDataset(rows, false)
			wi.ColNulls = [MaxCols][]uint64{}
			effRows := rows
			if useSel {
				sel := make([]uint32, rows/2+1)
				for i := range sel {
					sel[i] = uint32((i * 3) % rows)
				}
				wi.SelIndices = sel
				effRows = len(sel)
			}
			need := effRows * rowBytes

			// Exact 0-byte slack parity check.
			wantBuf := make([]byte, need)
			wiWant := wi
			wiWant.Out = wantBuf
			wantN, err := EvalWireBinaryFallback(specs, &wiWant)
			if err != nil || wantN != need {
				t.Fatalf("rows=%d sel=%v fallback n=%d err=%v", rows, useSel, wantN, err)
			}

			// ARM64 NoNull emulator.
			wiA := wi
			wiA.Out = make([]byte, need)
			mA := newWireEmuMem(specs, &wiA)
			if err := runARM64WireEmu(words, mA); err != nil {
				t.Fatalf("rows=%d sel=%v ARM64 NoNull emu: %v", rows, useSel, err)
			}
			if int(mA.outPos()) != wantN || mA.oobFlag() != 0 || !bytes.Equal(mA.out, wantBuf) {
				t.Fatalf("rows=%d sel=%v ARM64 NoNull mismatch n=%d want=%d oob=%d", rows, useSel, mA.outPos(), wantN, mA.oobFlag())
			}

			// AMD64 NoNull emulator.
			wiX := wi
			wiX.Out = make([]byte, need)
			mX := newWireEmuMem(specs, &wiX)
			if err := runAMD64WireEmu(xCode, mX); err != nil {
				t.Fatalf("rows=%d sel=%v AMD64 NoNull emu: %v", rows, useSel, err)
			}
			if int(mX.outPos()) != wantN || mX.oobFlag() != 0 || !bytes.Equal(mX.out, wantBuf) {
				t.Fatalf("rows=%d sel=%v AMD64 NoNull mismatch n=%d want=%d oob=%d", rows, useSel, mX.outPos(), wantN, mX.oobFlag())
			}

			// 1-byte short OOB check on non-empty inputs.
			if need > 0 {
				short := wi
				short.Out = make([]byte, need-1)
				msA := newWireEmuMem(specs, &short)
				if err := runARM64WireEmu(words, msA); err != nil {
					t.Fatalf("rows=%d sel=%v ARM64 short emu: %v", rows, useSel, err)
				}
				if msA.oobFlag() != 1 || msA.outPos() != 0 {
					t.Fatalf("rows=%d sel=%v ARM64 expected OOB on 1-byte short", rows, useSel)
				}

				msX := newWireEmuMem(specs, &short)
				if err := runAMD64WireEmu(xCode, msX); err != nil {
					t.Fatalf("rows=%d sel=%v AMD64 short emu: %v", rows, useSel, err)
				}
				if msX.oobFlag() != 1 || msX.outPos() != 0 {
					t.Fatalf("rows=%d sel=%v AMD64 expected OOB on 1-byte short", rows, useSel)
				}
			}
		}
	}

	// Overflow check: huge RowCount * rowBytes must trip UMULH/MUL overflow guard with OOBFlag=1.
	_, wi := makeWireFixedDataset(1, false)
	wi.Out = make([]byte, 128)
	mOA := newWireEmuMem(specs, &wi)
	binary.LittleEndian.PutUint64(mOA.args[offWireRowCount:], math.MaxUint64/4)
	if err := runARM64WireEmu(words, mOA); err != nil {
		t.Fatalf("ARM64 overflow emu: %v", err)
	}
	if mOA.oobFlag() != 1 {
		t.Fatalf("ARM64 expected OOBFlag=1 on RowCount*rowBytes overflow")
	}
	mOX := newWireEmuMem(specs, &wi)
	binary.LittleEndian.PutUint64(mOX.args[offWireRowCount:], math.MaxUint64/4)
	if err := runAMD64WireEmu(xCode, mOX); err != nil {
		t.Fatalf("AMD64 overflow emu: %v", err)
	}
	if mOX.oobFlag() != 1 {
		t.Fatalf("AMD64 expected OOBFlag=1 on RowCount*rowBytes overflow")
	}

	// Verify CompiledWireBinary returns ErrBounds on short buffer cleanly.
	cw, err := CompileWireBinary(specs)
	if err != nil {
		t.Fatal(err)
	}
	defer cw.Close()
	_, wiShort := makeWireFixedDataset(4, false)
	wiShort.Out = make([]byte, 4*rowBytes-1)
	if _, err := cw.Emit(&wiShort); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds, got %v", err)
	}
}

func TestWave7OptCSEAndFloatFastStencil(t *testing.T) {
	// Duplicate HashMix64(col0) nodes must be coalesced by cseOnlyCore without altering semantics.
	p := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			Unary(OpHashMix64, 0),
			Unary(OpHashMix64, 0),
			Binary(OpAdd, 1, 2),
		},
		FilterNode: -1, ValueNode: 3, Sink: SinkSumI64,
	}
	opt, err := Optimize(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(opt.Nodes) != 3 {
		t.Fatalf("expected CSE to collapse duplicate HashMix64 to 3 nodes, got %d: %+v", len(opt.Nodes), opt.Nodes)
	}

	// OpF64Min2 / OpF64Max2 must remain non-commutative.
	if opMeta[OpF64Min2].Commutative || opMeta[OpF64Max2].Commutative {
		t.Fatalf("OpF64Min2/OpF64Max2 must never be marked Commutative")
	}

	// FloatFast F64Cmp + SumF64 matches pre-compiled StencilBank entry.
	bank, err := NewStencilBank(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	pf := &Program{
		NumCols: 2,
		Nodes: []Node{
			F64ColRef(0), F64Const(5.0), Binary(OpF64Gt, 0, 1), F64ColRef(1),
		},
		FilterNode: 2, ValueNode: 3, Sink: SinkSumF64, FloatMode: FloatFast,
	}
	cp, _, _, ok := bank.Match(pf)
	if !ok || cp == nil {
		t.Fatalf("expected StencilBank hit for FloatFast F64Gt + SumF64")
	}
}
