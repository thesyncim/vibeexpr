package exprjit

import (
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// tv_simd_smt_test.go implements independent Z3 symbolic translation validation
// (pure SMT-LIB 2.6 QF_BV) for:
//  1. ARM64 NEON 2-wide (4-row unrolled) loops emitted by EmitARM64NEON().
//  2. AMD64 AVX2 4-wide loops emitted by EmitAMD64AVX2().
//  3. ARM64 & AMD64 Int128 kernels emitted by EmitARM64Int128() / EmitAMD64Int128().
//  4. ARM64 & AMD64 StringView16 inline-string kernels (len <= 12) emitted by
//     EmitARM64StrView16() / EmitAMD64StrView16().
//
// None of the decoders or symbolic lifters share any encoding or decoding logic
// with the emitters or verifiers.

func findZ3SIMD(t *testing.T) string {
	t.Helper()
	if p, err := exec.LookPath("z3"); err == nil {
		return p
	}
	if _, err := os.Stat("/opt/homebrew/bin/z3"); err == nil {
		return "/opt/homebrew/bin/z3"
	}
	if os.Getenv("REQUIRE_Z3") == "1" {
		t.Fatalf("REQUIRE_Z3=1 but z3 not found in PATH or /opt/homebrew/bin/z3")
	}
	t.Skipf("z3 not found in PATH or /opt/homebrew/bin/z3; skipping SMT SIMD translation validation (set REQUIRE_Z3=1 to fail)")
	return ""
}

const bvAllOnes = "#xffffffffffffffff"

// --- Generic SMT helpers for 65/96/128-bit bitvectors ---

func (c *smtCtx) defBVN(bits int, expr string) string {
	name := c.fresh(fmt.Sprintf("w%d", bits))
	fmt.Fprintf(&c.buf, "(declare-const %s (_ BitVec %d))\n(assert (= %s %s))\n", name, bits, name, expr)
	return name
}

func (c *smtCtx) bvCmpMask(pred string) string {
	return c.defBV64(fmt.Sprintf("(ite %s %s %s)", pred, bvAllOnes, bvZero))
}

func (c *smtCtx) addFlagsARM64(a, b string) tvFlags {
	r := c.bvAdd(a, b)
	ext := c.defBVN(65, fmt.Sprintf("(bvadd ((_ zero_extend 1) %s) ((_ zero_extend 1) %s))", a, b))
	sext := c.defBVN(65, fmt.Sprintf("(bvadd ((_ sign_extend 1) %s) ((_ sign_extend 1) %s))", a, b))
	return tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(= ((_ extract 64 64) %s) #b1)", ext)),
		v:  c.defBool(fmt.Sprintf("(distinct ((_ extract 64 64) %s) ((_ extract 63 63) %s))", sext, sext)),
	}
}

func (c *smtCtx) adcFlagsARM64(a, b, cin string) (string, tvFlags) {
	c65 := fmt.Sprintf("(ite %s (_ bv1 65) (_ bv0 65))", cin)
	ext := c.defBVN(65, fmt.Sprintf("(bvadd (bvadd ((_ zero_extend 1) %s) ((_ zero_extend 1) %s)) %s)", a, b, c65))
	sext := c.defBVN(65, fmt.Sprintf("(bvadd (bvadd ((_ sign_extend 1) %s) ((_ sign_extend 1) %s)) %s)", a, b, c65))
	r := c.defBV64(fmt.Sprintf("((_ extract 63 0) %s)", ext))
	return r, tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(= ((_ extract 64 64) %s) #b1)", ext)),
		v:  c.defBool(fmt.Sprintf("(distinct ((_ extract 64 64) %s) ((_ extract 63 63) %s))", sext, sext)),
	}
}

func (c *smtCtx) sbcFlagsARM64(a, b, cin string) (string, tvFlags) {
	// ARM64 SBCS computes a + ~b + C (where C=1 means no borrow).
	nb := c.bvNot(b)
	c65 := fmt.Sprintf("(ite %s (_ bv1 65) (_ bv0 65))", cin)
	ext := c.defBVN(65, fmt.Sprintf("(bvadd (bvadd ((_ zero_extend 1) %s) ((_ zero_extend 1) %s)) %s)", a, nb, c65))
	sext := c.defBVN(65, fmt.Sprintf("(bvadd (bvadd ((_ sign_extend 1) %s) ((_ sign_extend 1) %s)) %s)", a, nb, c65))
	r := c.defBV64(fmt.Sprintf("((_ extract 63 0) %s)", ext))
	return r, tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(= ((_ extract 64 64) %s) #b1)", ext)),
		v:  c.defBool(fmt.Sprintf("(distinct ((_ extract 64 64) %s) ((_ extract 63 63) %s))", sext, sext)),
	}
}

func (c *smtCtx) adcFlagsX64(a, b, cin string) (string, tvFlags) {
	c65 := fmt.Sprintf("(ite %s (_ bv1 65) (_ bv0 65))", cin)
	ext := c.defBVN(65, fmt.Sprintf("(bvadd (bvadd ((_ zero_extend 1) %s) ((_ zero_extend 1) %s)) %s)", a, b, c65))
	sext := c.defBVN(65, fmt.Sprintf("(bvadd (bvadd ((_ sign_extend 1) %s) ((_ sign_extend 1) %s)) %s)", a, b, c65))
	r := c.defBV64(fmt.Sprintf("((_ extract 63 0) %s)", ext))
	return r, tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(= ((_ extract 64 64) %s) #b1)", ext)),
		v:  c.defBool(fmt.Sprintf("(distinct ((_ extract 64 64) %s) ((_ extract 63 63) %s))", sext, sext)),
	}
}

func (c *smtCtx) sbbFlagsX64(a, b, cin string) (string, tvFlags) {
	c65 := fmt.Sprintf("(ite %s (_ bv1 65) (_ bv0 65))", cin)
	ext := c.defBVN(65, fmt.Sprintf("(bvsub (bvsub ((_ zero_extend 1) %s) ((_ zero_extend 1) %s)) %s)", a, b, c65))
	sext := c.defBVN(65, fmt.Sprintf("(bvsub (bvsub ((_ sign_extend 1) %s) ((_ sign_extend 1) %s)) %s)", a, b, c65))
	r := c.defBV64(fmt.Sprintf("((_ extract 63 0) %s)", ext))
	return r, tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(= ((_ extract 64 64) %s) #b1)", ext)),
		v:  c.defBool(fmt.Sprintf("(distinct ((_ extract 64 64) %s) ((_ extract 63 63) %s))", sext, sext)),
	}
}

func (c *smtCtx) bvShlUnmasked64(a, b string) string {
	// Hardware x86-64/ARM64 LSLV masks by 63 for 64-bit regs.
	return c.bvShl(a, b)
}

func (c *smtCtx) bvLShrUnmasked64(a, b string) string {
	return c.bvLShr(a, b)
}

// toDefineFunScript rewrites fresh SSA pairs:
//
//	(declare-const <sym> <sort>)
//	(assert (= <sym> <expr>))
//
// into (define-fun <sym> () <sort> <expr>).
// Logically identical, and lets Z3's QF_BV preprocessor flatten associative
// bvadd/bvand/ite trees in ~15ms instead of stalling in bit-blasted SAT.
func toDefineFunScript(script string) string {
	lines := strings.Split(script, "\n")
	var out strings.Builder
	out.Grow(len(script))
	for i := 0; i < len(lines); i++ {
		ln := lines[i]
		if i+1 < len(lines) && strings.HasPrefix(ln, "(declare-const ") {
			rest := strings.TrimPrefix(ln, "(declare-const ")
			sp := strings.IndexByte(rest, ' ')
			if sp > 0 && strings.HasSuffix(rest, ")") {
				sym := rest[:sp]
				sort := rest[sp+1 : len(rest)-1]
				prefix := "(assert (= " + sym + " "
				nxt := lines[i+1]
				if strings.HasPrefix(nxt, prefix) && strings.HasSuffix(nxt, "))") {
					expr := nxt[len(prefix) : len(nxt)-2]
					fmt.Fprintf(&out, "(define-fun %s () %s %s)\n", sym, sort, expr)
					i++
					continue
				}
			}
		}
		out.WriteString(ln)
		out.WriteByte('\n')
	}
	return out.String()
}

func assertUNSAT(t *testing.T, z3Path, tag string, c *smtCtx, negGoal string) {
	t.Helper()
	c.assertExpr(negGoal)
	c.buf.WriteString("(check-sat)\n")
	script := toDefineFunScript(c.buf.String())
	out := runZ3(t, z3Path, script)
	if out != "unsat" {
		model := runZ3(t, z3Path, script+"(get-model)\n")
		t.Fatalf("[%s] FAILED: z3 returned %q (want unsat)\nmodel:\n%s", tag, out, model)
	}
}

// ============================================================================
// 1. ARM64 NEON 2-Wide (4-Row Unrolled) Symbolic Translation Validation
// ============================================================================

type simdTVInputs struct {
	cols         [MaxCols][4]string
	ptrArgsAddr  string
	ptrColAddr   [MaxCols]string
	rowCount     string
	initOutCount string
	initOutSum   string
}

func newSIMDTVInputs(c *smtCtx, p *Program) *simdTVInputs {
	nonNullPtr := func(name string) string {
		s := c.declBV64(name)
		c.assertExpr(fmt.Sprintf("(distinct %s %s)", s, bvZero))
		return s
	}
	inp := &simdTVInputs{
		ptrArgsAddr:  nonNullPtr("ptr_args"),
		rowCount:     c.declBV64("row_count"),
		initOutCount: c.declBV64("init_out_count"),
		initOutSum:   c.declBV64("init_out_sum"),
	}
	c.assertExpr(fmt.Sprintf("(bvuge %s %s)", inp.rowCount, bvLit(4)))
	for col := range p.NumCols {
		inp.ptrColAddr[col] = nonNullPtr(fmt.Sprintf("ptr_col%d", col))
		for lane := range 4 {
			inp.cols[col][lane] = c.declBV64(fmt.Sprintf("c%d_r%d", col, lane))
		}
	}
	return inp
}

func liftIR4Rows(c *smtCtx, p *Program, inp *simdTVInputs) (wantCount, wantSum string, err error) {
	wantCount = inp.initOutCount
	wantSum = inp.initOutSum
	for lane := range 4 {
		rowInp := &tvInputs{}
		for col := range p.NumCols {
			rowInp.cols[col] = inp.cols[col][lane]
			rowInp.colNullBits[col] = "false"
		}
		var pass string
		if p.FilterNode >= 0 {
			fp := *p
			fp.ValueNode = p.FilterNode
			fv, _, ferr := liftIR(c, &fp, rowInp)
			if ferr != nil {
				return "", "", ferr
			}
			pass = c.bvNZ(fv)
		} else {
			pass = "true"
		}
		wantCount = c.bvAdd(wantCount, c.iteBV(pass, bvOne, bvZero))
		if p.Sink == SinkSumI64 {
			vv, _, verr := liftIR(c, p, rowInp)
			if verr != nil {
				return "", "", verr
			}
			wantSum = c.bvAdd(wantSum, c.iteBV(pass, vv, bvZero))
		}
	}
	return wantCount, wantSum, nil
}

type simdTVInputs8 struct {
	cols         [MaxCols][8]string
	ptrArgsAddr  string
	ptrColAddr   [MaxCols]string
	rowCount     string
	initOutCount string
	initOutSum   string
}

func newSIMDTVInputs8(c *smtCtx, p *Program) *simdTVInputs8 {
	nonNullPtr := func(name string) string {
		s := c.declBV64(name)
		c.assertExpr(fmt.Sprintf("(distinct %s %s)", s, bvZero))
		return s
	}
	inp := &simdTVInputs8{
		ptrArgsAddr:  nonNullPtr("ptr_args8"),
		rowCount:     c.declBV64("row_count8"),
		initOutCount: c.declBV64("init_out_count8"),
		initOutSum:   c.declBV64("init_out_sum8"),
	}
	c.assertExpr(fmt.Sprintf("(bvuge %s %s)", inp.rowCount, bvLit(8)))
	for col := range p.NumCols {
		inp.ptrColAddr[col] = nonNullPtr(fmt.Sprintf("ptr8_col%d", col))
		for lane := range 8 {
			inp.cols[col][lane] = c.declBV64(fmt.Sprintf("c%d_r8_%d", col, lane))
		}
	}
	return inp
}

func liftIR8Rows(c *smtCtx, p *Program, inp *simdTVInputs8) (wantCount, wantSum string, err error) {
	wantCount = inp.initOutCount
	wantSum = inp.initOutSum
	for lane := range 8 {
		rowInp := &tvInputs{}
		for col := range p.NumCols {
			rowInp.cols[col] = inp.cols[col][lane]
			rowInp.colNullBits[col] = "false"
		}
		var pass string
		if p.FilterNode >= 0 {
			fp := *p
			fp.ValueNode = p.FilterNode
			fv, _, ferr := liftIR(c, &fp, rowInp)
			if ferr != nil {
				return "", "", ferr
			}
			pass = c.bvNZ(fv)
		} else {
			pass = "true"
		}
		wantCount = c.bvAdd(wantCount, c.iteBV(pass, bvOne, bvZero))
		if p.Sink == SinkSumI64 {
			vv, _, verr := liftIR(c, p, rowInp)
			if verr != nil {
				return "", "", verr
			}
			wantSum = c.bvAdd(wantSum, c.iteBV(pass, vv, bvZero))
		}
	}
	return wantCount, wantSum, nil
}

type neonState struct {
	pcCond   string
	regs     [16]tvVal
	vregs    [32][2]string
	flags    tvFlags
	outCount string
	outSum   string
}

func (s *neonState) clonePtr() *neonState {
	cp := *s
	return &cp
}

func (c *smtCtx) mergeNEONState(dst, src *neonState) *neonState {
	if dst == nil {
		return src.clonePtr()
	}
	if src == nil {
		return dst
	}
	useSrc := src.pcCond
	out := &neonState{
		pcCond:   c.bOr(dst.pcCond, useSrc),
		flags:    c.iteFlags(useSrc, src.flags, dst.flags),
		outCount: c.iteBV(useSrc, src.outCount, dst.outCount),
		outSum:   c.iteBV(useSrc, src.outSum, dst.outSum),
	}
	for r := range 16 {
		mv, _ := c.mergeVal(useSrc, src.regs[r], dst.regs[r])
		out.regs[r] = mv
	}
	for v := range 32 {
		out.vregs[v][0] = c.iteBV(useSrc, src.vregs[v][0], dst.vregs[v][0])
		out.vregs[v][1] = c.iteBV(useSrc, src.vregs[v][1], dst.vregs[v][1])
	}
	return out
}

func findARM64NEONLoop(words []uint32) (vecHead, backVec, skipVecTarget int, err error) {
	// Prologue guard: CMP X2, #4 (0xF100105F); B.LT skipVec4.
	skipVecTarget = -1
	for pc := 1; pc < len(words); pc++ {
		w := words[pc]
		if words[pc-1] == 0xF100105F && (w&0xFF000010) == 0x54000000 && (w&15) == 11 {
			imm := int32(w<<8) >> 13
			skipVecTarget = pc + int(imm)
			break
		}
	}
	if skipVecTarget < 0 {
		return 0, 0, 0, fmt.Errorf("ARM64 NEON skipVec4 guard not found")
	}
	// Back branch: ADD X1, X1, #4 (0x91001021); ADD X3, X1, #3 (0x91000C23); CMP X3, X2 (0xEB02007F); B.LT vecHead.
	for pc := 3; pc < len(words)-1; pc++ {
		w := words[pc]
		if (w&0xFF000010) == 0x54000000 && (w&15) == 11 &&
			words[pc-3] == 0x91001021 && words[pc-2] == 0x91000C23 && words[pc-1] == 0xEB02007F {
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target < pc {
				return target, pc, skipVecTarget, nil
			}
		}
	}
	return 0, 0, 0, fmt.Errorf("ARM64 NEON 4-row loop not found")
}

func liftARM64NEON4Row(c *smtCtx, words []uint32, inp *simdTVInputs) (outCount, outSum string, err error) {
	vecHead, backVec, skipVecTarget, err := findARM64NEONLoop(words)
	if err != nil {
		return "", "", err
	}
	if len(words) == 0 || words[len(words)-1] != 0xD65F03C0 {
		return "", "", fmt.Errorf("ARM64 NEON stream missing trailing RET")
	}

	readReg := func(st *neonState, r uint32) tvVal {
		if r == 31 {
			return bvVal(bvZero)
		}
		return st.regs[r]
	}
	writeReg := func(st *neonState, r uint32, v tvVal) error {
		if r == 31 {
			return nil
		}
		if r >= 16 {
			return fmt.Errorf("unexpected write to ARM64 GPR X%d", r)
		}
		st.regs[r] = v
		return nil
	}

	execOne := func(pc int, st *neonState) (fallPC int, fallSt *neonState, takenPC int, takenSt *neonState, err error) {
		w := words[pc]
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31
		fallPC = pc + 1
		fallSt = st
		takenPC = -1

		switch {
		// --- Scalar instructions ---
		case (w & 0xFF800000) == 0xD2800000: // MOVZ
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			if err := writeReg(st, rd, bvVal(bvLit(imm16<<hw))); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFF800000) == 0xF2800000: // MOVK
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			cur := readReg(st, rd).bv
			nv := c.bvOr(c.bvAnd(cur, bvLit(^(uint64(0xFFFF)<<hw))), bvLit(imm16<<hw))
			if err := writeReg(st, rd, bvVal(nv)); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFF800000) == 0x92800000: // MOVN
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			if err := writeReg(st, rd, bvVal(bvLit(^(imm16 << hw)))); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFC00000) == 0x91000000: // ADD imm12
			imm12 := uint64((w >> 10) & 0xFFF)
			a := readReg(st, rn)
			nv := tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: c.bvAdd(a.bv, bvLit(imm12))}
			if err := writeReg(st, rd, nv); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFC00000) == 0xD1000000: // SUB imm12
			imm12 := uint64((w >> 10) & 0xFFF)
			if err := writeReg(st, rd, bvVal(c.bvSub(readReg(st, rn).bv, bvLit(imm12)))); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFC00000) == 0xF1000000: // SUBS XZR, Xn, #imm12
			if rd != 31 {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d SUBS imm rd=%d != XZR", pc, rd)
			}
			imm12 := uint64((w >> 10) & 0xFFF)
			st.flags = c.subFlagsARM64(readReg(st, rn).bv, bvLit(imm12))
		case (w & 0xFFE00000) == 0x8B000000: // ADD Xd, Xn, Xm, LSL #imm6
			sh := (w >> 10) & 63
			a := readReg(st, rn)
			b := readReg(st, rm)
			bSh := b.bv
			if sh != 0 {
				bSh = c.bvShl(bSh, bvLit(uint64(sh)))
			}
			sum := c.bvAdd(a.bv, bSh)
			if a.kind != ptrNone && b.kind == ptrNone {
				err = writeReg(st, rd, tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: sum})
			} else if b.kind != ptrNone && a.kind == ptrNone && sh == 0 {
				err = writeReg(st, rd, tvVal{kind: b.kind, ptrIdx: b.ptrIdx, bv: sum})
			} else {
				err = writeReg(st, rd, bvVal(sum))
			}
			if err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFE0FC00) == 0xCB000000: // SUB reg
			if err := writeReg(st, rd, bvVal(c.bvSub(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFE0FC00) == 0xEB000000: // SUBS XZR, Xn, Xm
			if rd != 31 {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d SUBS reg rd=%d != XZR", pc, rd)
			}
			st.flags = c.subFlagsARM64(readReg(st, rn).bv, readReg(st, rm).bv)
		case (w & 0xFFC00000) == 0xF9400000: // LDR Xt, [Xn, #uimm*8]
			off := uint32(((w >> 10) & 0xFFF) << 3)
			base := readReg(st, rn)
			if base.kind != ptrArgs {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d LDR base kind %d != ptrArgs", pc, base.kind)
			}
			var v tvVal
			switch {
			case off == offRowCount:
				v = bvVal(inp.rowCount)
			case off == offOutCount:
				v = bvVal(st.outCount)
			case off == offOutSum:
				v = bvVal(st.outSum)
			case off >= offCols && off < offColNulls && (off-offCols)%8 == 0:
				idx := int((off - offCols) / 8)
				v = tvVal{kind: ptrCol, ptrIdx: idx, bv: inp.ptrColAddr[idx]}
			default:
				return 0, nil, -1, nil, fmt.Errorf("pc=%d unsupported NEON args LDR offset %d", pc, off)
			}
			if err := writeReg(st, rd, v); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFC00000) == 0xF9000000: // STR Xt, [Xn, #uimm*8]
			off := uint32(((w >> 10) & 0xFFF) << 3)
			base := readReg(st, rn)
			if base.kind != ptrArgs {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d STR base kind %d != ptrArgs", pc, base.kind)
			}
			switch off {
			case offOutCount:
				st.outCount = readReg(st, rd).bv
			case offOutSum:
				st.outSum = readReg(st, rd).bv
			default:
				return 0, nil, -1, nil, fmt.Errorf("pc=%d unsupported NEON args STR offset %d", pc, off)
			}
		case (w & 0xFFE0FC00) == 0xF8A07800: // PRFM L1KEEP hint (no-op)
		case (w & 0xFC000000) == 0x14000000: // B #imm26
			imm := int32(w<<6) >> 6
			fallPC = -1
			fallSt = nil
			takenPC = pc + int(imm)
			takenSt = st
		case (w & 0xFF000010) == 0x54000000: // B.cond #imm19
			imm := int32(w<<8) >> 13
			cond := w & 15
			cb, cerr := c.evalARM64Cond(st.flags, cond)
			if cerr != nil {
				return 0, nil, -1, nil, cerr
			}
			takenSt = st.clonePtr()
			takenSt.pcCond = c.bAnd(st.pcCond, cb)
			takenPC = pc + int(imm)
			fallSt.pcCond = c.bAnd(st.pcCond, c.bNot(cb))
		case (w & 0xFF000000) == 0xB4000000: // CBZ
			imm := int32(w<<8) >> 13
			cb := c.defBool(fmt.Sprintf("(= %s %s)", readReg(st, rd).bv, bvZero))
			takenSt = st.clonePtr()
			takenSt.pcCond = c.bAnd(st.pcCond, cb)
			takenPC = pc + int(imm)
			fallSt.pcCond = c.bAnd(st.pcCond, c.bNot(cb))
		case (w & 0xFF000000) == 0xB5000000: // CBNZ
			imm := int32(w<<8) >> 13
			cb := c.bvNZ(readReg(st, rd).bv)
			takenSt = st.clonePtr()
			takenSt.pcCond = c.bAnd(st.pcCond, cb)
			takenPC = pc + int(imm)
			fallSt.pcCond = c.bAnd(st.pcCond, c.bNot(cb))

		// --- ARM64 NEON 2D / 16B instructions ---
		case (w & 0xFFC00000) == 0x3DC00000: // LDR Qt, [Xn, #imm12*16]
			off := ((w >> 10) & 0xFFF) << 4
			base := readReg(st, rn)
			if base.kind != ptrCol {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d LDR Q base kind %d != ptrCol", pc, base.kind)
			}
			pair := off / 16
			if pair > 1 {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d LDR Q unexpected byteOff %d", pc, off)
			}
			st.vregs[rd][0] = inp.cols[base.ptrIdx][pair*2]
			st.vregs[rd][1] = inp.cols[base.ptrIdx][pair*2+1]
		case (w & 0xFFFFFC00) == 0x4E080C00: // DUP Vd.2D, Xn
			val := readReg(st, rn).bv
			st.vregs[rd][0] = val
			st.vregs[rd][1] = val
		case (w & 0xFFEFFC00) == 0x4E083C00: // UMOV Xd, Vn.D[lane]
			lane := (w >> 20) & 1
			if err := writeReg(st, rd, bvVal(st.vregs[rn][lane])); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFE0FC00) == 0x4EE08400: // ADD Vd.2D, Vn.2D, Vm.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvAdd(st.vregs[rn][l], st.vregs[rm][l])
			}
		case (w & 0xFFE0FC00) == 0x6EE08400: // SUB Vd.2D, Vn.2D, Vm.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvSub(st.vregs[rn][l], st.vregs[rm][l])
			}
		case (w & 0xFFE0FC00) == 0x6EE08C00: // CMEQ Vd.2D, Vn.2D, Vm.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvCmpMask(fmt.Sprintf("(= %s %s)", st.vregs[rn][l], st.vregs[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x4EE03400: // CMGT Vd.2D, Vn.2D, Vm.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvCmpMask(fmt.Sprintf("(bvsgt %s %s)", st.vregs[rn][l], st.vregs[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x4EE03C00: // CMGE Vd.2D, Vn.2D, Vm.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvCmpMask(fmt.Sprintf("(bvsge %s %s)", st.vregs[rn][l], st.vregs[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x6EE03C00: // CMHS Vd.2D, Vn.2D, Vm.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvCmpMask(fmt.Sprintf("(bvuge %s %s)", st.vregs[rn][l], st.vregs[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x6EE03400: // CMHI Vd.2D, Vn.2D, Vm.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvCmpMask(fmt.Sprintf("(bvugt %s %s)", st.vregs[rn][l], st.vregs[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x4E201C00: // AND Vd.16B, Vn.16B, Vm.16B
			for l := range 2 {
				st.vregs[rd][l] = c.bvAnd(st.vregs[rn][l], st.vregs[rm][l])
			}
		case (w & 0xFFE0FC00) == 0x4E601C00: // BIC Vd.16B, Vn.16B, Vm.16B
			for l := range 2 {
				st.vregs[rd][l] = c.bvAnd(st.vregs[rn][l], c.bvNot(st.vregs[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x4EA01C00: // ORR Vd.16B, Vn.16B, Vm.16B
			for l := range 2 {
				st.vregs[rd][l] = c.bvOr(st.vregs[rn][l], st.vregs[rm][l])
			}
		case (w & 0xFFE0FC00) == 0x6E201C00: // EOR Vd.16B, Vn.16B, Vm.16B
			for l := range 2 {
				st.vregs[rd][l] = c.bvXor(st.vregs[rn][l], st.vregs[rm][l])
			}
		case (w & 0xFFE0FC00) == 0x6E601C00: // BSL Vd.16B, Vn.16B, Vm.16B
			for l := range 2 {
				m := st.vregs[rd][l]
				tPart := c.bvAnd(m, st.vregs[rn][l])
				fPart := c.bvAnd(c.bvNot(m), st.vregs[rm][l])
				st.vregs[rd][l] = c.bvOr(tPart, fPart)
			}
		case (w & 0xFFFFFC00) == 0x6E205800: // NOT Vd.16B, Vn.16B
			for l := range 2 {
				st.vregs[rd][l] = c.bvNot(st.vregs[rn][l])
			}
		case (w & 0xFFFFFC00) == 0x6EE0B800: // NEG Vd.2D, Vn.2D
			for l := range 2 {
				st.vregs[rd][l] = c.bvNeg(st.vregs[rn][l])
			}
		default:
			return 0, nil, -1, nil, fmt.Errorf("pc=%d unsupported ARM64 NEON instruction %#08x", pc, w)
		}
		return fallPC, fallSt, takenPC, takenSt, nil
	}

	initSt := &neonState{
		pcCond:   "true",
		flags:    tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		outCount: inp.initOutCount,
		outSum:   inp.initOutSum,
	}
	for r := range 16 {
		initSt.regs[r] = bvVal(bvZero)
	}
	for v := range 32 {
		initSt.vregs[v] = [2]string{bvZero, bvZero}
	}
	initSt.regs[0] = tvVal{kind: ptrArgs, bv: inp.ptrArgsAddr}

	// 1. Walk prologue 0..vecHead (skipping earlyRet CBZ X2 and skipVec4 B.LT).
	pending := map[int]*neonState{0: initSt}
	for pc := 0; pc < vecHead; pc++ {
		st, ok := pending[pc]
		if !ok {
			continue
		}
		w := words[pc]
		if (w&0xFF000000) == 0xB4000000 && (w&31) == 2 {
			pending[pc+1] = c.mergeNEONState(pending[pc+1], st)
			continue
		}
		if pc > 0 && words[pc-1] == 0xF100105F && (w&0xFF000010) == 0x54000000 && (w&15) == 11 {
			pending[pc+1] = c.mergeNEONState(pending[pc+1], st)
			continue
		}
		fPC, fSt, tPC, tSt, err := execOne(pc, st)
		if err != nil {
			return "", "", err
		}
		if fSt != nil && fPC >= 0 && fPC <= vecHead {
			pending[fPC] = c.mergeNEONState(pending[fPC], fSt)
		}
		if tSt != nil && tPC >= 0 && tPC <= vecHead {
			pending[tPC] = c.mergeNEONState(pending[tPC], tSt)
		}
	}
	entry := pending[vecHead]
	if entry == nil {
		return "", "", fmt.Errorf("ARM64 NEON prologue did not reach vecHead=%d", vecHead)
	}
	entry.pcCond = "true"
	entry.regs[1] = bvVal(bvZero)

	// 2. Symbolically execute one 4-row iteration vecHead..backVec-1.
	iterPending := map[int]*neonState{vecHead: entry}
	for pc := vecHead; pc < backVec; pc++ {
		st, ok := iterPending[pc]
		if !ok {
			continue
		}
		fPC, fSt, tPC, tSt, err := execOne(pc, st)
		if err != nil {
			return "", "", err
		}
		if fSt != nil && fPC > pc && fPC <= backVec {
			iterPending[fPC] = c.mergeNEONState(iterPending[fPC], fSt)
		}
		if tSt != nil {
			if tPC <= pc {
				return "", "", fmt.Errorf("unexpected backward branch pc=%d -> %d inside NEON loop", pc, tPC)
			}
			if tPC > pc && tPC <= backVec {
				iterPending[tPC] = c.mergeNEONState(iterPending[tPC], tSt)
			}
		}
	}
	afterLoop := iterPending[backVec]
	if afterLoop == nil {
		return "", "", fmt.Errorf("ARM64 NEON loop body did not reach backVec=%d", backVec)
	}
	afterLoop.pcCond = "true"

	// 3. Execute horizontal reduction backVec+1 .. skipVecTarget and the flush STRs immediately after.
	redPending := map[int]*neonState{backVec + 1: afterLoop}
	for pc := backVec + 1; pc < skipVecTarget; pc++ {
		st, ok := redPending[pc]
		if !ok {
			continue
		}
		fPC, fSt, tPC, tSt, err := execOne(pc, st)
		if err != nil {
			return "", "", err
		}
		if fSt != nil && fPC > pc && fPC <= skipVecTarget {
			redPending[fPC] = c.mergeNEONState(redPending[fPC], fSt)
		}
		if tSt != nil && tPC > pc && tPC <= skipVecTarget {
			redPending[tPC] = c.mergeNEONState(redPending[tPC], tSt)
		}
	}
	finalSt := redPending[skipVecTarget]
	if finalSt == nil {
		return "", "", fmt.Errorf("ARM64 NEON reduction did not reach skipVecTarget=%d", skipVecTarget)
	}
	// Execute flush STR Xt, [X0, #offOutCount] (and optional offOutSum).
	for pc := skipVecTarget; pc < len(words)-1; pc++ {
		w := words[pc]
		if (w & 0xFFC00000) != 0xF9000000 {
			break
		}
		_, _, _, _, err := execOne(pc, finalSt)
		if err != nil {
			return "", "", err
		}
	}
	return finalSt.outCount, finalSt.outSum, nil
}

func neonAVX2Cases(includeBetween bool) []tvCase {
	mk := func(sink SinkKind, numCols int, nodes []Node, filter, val int) *Program {
		return &Program{
			NumCols:    numCols,
			Nodes:      nodes,
			FilterNode: filter,
			ValueNode:  val,
			GroupCol:   -1,
			Sink:       sink,
		}
	}
	cases := []tvCase{
		{
			name: "count_add_gt",
			prog: mk(SinkCount, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpAdd, A: 0, B: 1},
				{Op: OpConstI64, Imm: 100},
				{Op: OpGt, A: 2, B: 3},
			}, 4, -1),
		},
		{
			name: "count_sub_lt",
			prog: mk(SinkCount, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpSub, A: 0, B: 1},
				{Op: OpLt, A: 2, B: 0},
			}, 3, -1),
		},
		{
			name: "count_bitand_eq",
			prog: mk(SinkCount, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpBitAnd, A: 0, B: 1},
				{Op: OpConstI64, Imm: 0x0F0F},
				{Op: OpEq, A: 2, B: 3},
			}, 4, -1),
		},
		{
			name: "count_bitor_ne",
			prog: mk(SinkCount, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpBitOr, A: 0, B: 1},
				{Op: OpConstI64, Imm: 0},
				{Op: OpNe, A: 2, B: 3},
			}, 4, -1),
		},
		{
			name: "count_bitxor_le",
			prog: mk(SinkCount, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpBitXor, A: 0, B: 1},
				{Op: OpConstI64, Imm: -5},
				{Op: OpLe, A: 2, B: 3},
			}, 4, -1),
		},
		{
			name: "count_ge",
			prog: mk(SinkCount, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpGe, A: 0, B: 1},
			}, 2, -1),
		},
		{
			name: "count_and_or_not",
			prog: mk(SinkCount, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 0},
				{Op: OpConstI64, Imm: 50},
				{Op: OpGt, A: 0, B: 2},
				{Op: OpLt, A: 1, B: 3},
				{Op: OpEq, A: 0, B: 1},
				{Op: OpOr, A: 5, B: 6},
				{Op: OpAnd, A: 4, B: 7},
				{Op: OpNot, A: 8},
			}, 9, -1),
		},
		{
			name: "sum_add_gt",
			prog: mk(SinkSumI64, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpAdd, A: 0, B: 1},
				{Op: OpGt, A: 2, B: 0},
			}, 3, 2),
		},
		{
			name: "sum_sub_lt",
			prog: mk(SinkSumI64, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpSub, A: 0, B: 1},
				{Op: OpLt, A: 0, B: 1},
			}, 3, 2),
		},
		{
			name: "sum_bitand_eq",
			prog: mk(SinkSumI64, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpBitAnd, A: 0, B: 1},
				{Op: OpEq, A: 0, B: 1},
			}, 3, 2),
		},
		{
			name: "sum_bitor_ne",
			prog: mk(SinkSumI64, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpBitOr, A: 0, B: 1},
				{Op: OpNe, A: 0, B: 1},
			}, 3, 2),
		},
		{
			name: "sum_bitxor_le",
			prog: mk(SinkSumI64, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpBitXor, A: 0, B: 1},
				{Op: OpLe, A: 0, B: 1},
			}, 3, 2),
		},
		{
			name: "sum_ge",
			prog: mk(SinkSumI64, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpGe, A: 0, B: 1},
			}, 2, 0),
		},
		{
			name: "sum_and_or_not",
			prog: mk(SinkSumI64, 2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 10},
				{Op: OpGt, A: 0, B: 2},
				{Op: OpLt, A: 1, B: 2},
				{Op: OpOr, A: 3, B: 4},
				{Op: OpNot, A: 5},
				{Op: OpAnd, A: 3, B: 6},
			}, 7, 1),
		},
	}
	if includeBetween {
		cases = append(cases,
			tvCase{
				name: "count_between_span",
				prog: mk(SinkCount, 1, []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpConstI64, Imm: 5},
					{Op: OpConstI64, Imm: 100},
					{Op: OpBetween, A: 0, B: 1, C: 2},
				}, 3, -1),
			},
			tvCase{
				name: "count_between_eq",
				prog: mk(SinkCount, 1, []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpConstI64, Imm: 42},
					{Op: OpConstI64, Imm: 42},
					{Op: OpBetween, A: 0, B: 1, C: 2},
				}, 3, -1),
			},
			tvCase{
				name: "count_between_general",
				prog: mk(SinkCount, 3, []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpColRef, Col: 2},
					{Op: OpBetween, A: 0, B: 1, C: 2},
				}, 3, -1),
			},
			tvCase{
				name: "sum_between_span",
				prog: mk(SinkSumI64, 1, []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpConstI64, Imm: -100},
					{Op: OpConstI64, Imm: 200},
					{Op: OpBetween, A: 0, B: 1, C: 2},
				}, 3, 0),
			},
		)
	} else {
		cases = append(cases,
			tvCase{
				name: "count_unfiltered",
				prog: mk(SinkCount, 1, []Node{
					{Op: OpColRef, Col: 0},
				}, -1, -1),
			},
			tvCase{
				name: "sum_unfiltered_add",
				prog: mk(SinkSumI64, 2, []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpAdd, A: 0, B: 1},
				}, -1, 2),
			},
		)
	}
	return cases
}

func TestTVSIMDARM64NEON(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping ARM64 NEON SMT translation validation under -short")
	}
	z3Path := findZ3SIMD(t)
	cases := neonAVX2Cases(true)
	validated := 0
	for _, tc := range cases {
		vp, err := VerifyIR(tc.prog)
		if err != nil {
			t.Fatalf("[%s] VerifyIR: %v", tc.name, err)
		}
		words, _, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("[%s] EmitARM64NEON: %v", tc.name, err)
		}
		c := newSMTCtx()
		inp := newSIMDTVInputs(c, tc.prog)
		wantCnt, wantSum, err := liftIR4Rows(c, tc.prog, inp)
		if err != nil {
			t.Fatalf("[%s] liftIR4Rows: %v", tc.name, err)
		}
		gotCnt, gotSum, err := liftARM64NEON4Row(c, words, inp)
		if err != nil {
			t.Fatalf("[%s] liftARM64NEON4Row: %v", tc.name, err)
		}
		goal := fmt.Sprintf("(not (= %s %s))", gotCnt, wantCnt)
		if tc.prog.Sink == SinkSumI64 {
			goal = fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", gotCnt, wantCnt, gotSum, wantSum)
		}
		assertUNSAT(t, z3Path, "neon/"+tc.name, c, goal)
		validated++
	}
	t.Logf("ARM64 NEON SMT translation validation: %d/%d kernels proved UNSAT across all 2^64 inputs per lane", validated, len(cases))
}

// ============================================================================
// 2. AMD64 AVX2 4-Wide Symbolic Translation Validation
// ============================================================================

type avx2Inst struct {
	pc, next int
	op       string
	rd, rn   uint8
	rm, mask uint8
	imm      uint64
	disp     uint32
	idx      uint8
	cond     uint8
	target   int
	isDisp   bool
	isSIB    bool
}

func decodeAVX2Stream(code []byte) ([]avx2Inst, map[int]int, error) {
	if len(code) == 0 || code[len(code)-1] != 0xC3 {
		return nil, nil, fmt.Errorf("AMD64 AVX2 stream missing trailing RET")
	}
	var insts []avx2Inst
	offToIdx := make(map[int]int)
	skipVecOff := -1
	pos := 0
	for pos < len(code)-1 {
		if skipVecOff > 0 && pos >= skipVecOff {
			offToIdx[pos] = len(insts)
			break
		}
		start := pos
		offToIdx[start] = len(insts)
		b0 := code[pos]

		// VZEROUPPER: C5 F8 77
		if b0 == 0xC5 && pos+3 <= len(code)-1 && code[pos+1] == 0xF8 && code[pos+2] == 0x77 {
			pos += 3
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "vzeroupper"})
			continue
		}

		// VEX3: C4 b1 b2 op modrm [sib] [imm8]
		if b0 == 0xC4 {
			if pos+5 > len(code)-1 {
				return nil, nil, fmt.Errorf("pc=%d truncated VEX3", start)
			}
			b1, b2 := code[pos+1], code[pos+2]
			rexR := ((^b1) >> 7) & 1
			rexX := ((^b1) >> 6) & 1
			rexB := ((^b1) >> 5) & 1
			mmmmm := b1 & 0x1F
			wBit := (b2 >> 7) & 1
			vvvv := ((^b2) >> 3) & 0xF
			lBit := (b2 >> 2) & 1
			pp := b2 & 3
			op := code[pos+3]
			m := code[pos+4]
			pos += 5
			mod := m >> 6
			reg := (rexR << 3) | ((m >> 3) & 7)
			rm := (rexB << 3) | (m & 7)

			switch {
			case mmmmm == 1 && pp == 2 && lBit == 1 && op == 0x6F && mod == 0 && (m&7) == 4:
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vmovdqu_load", rd: reg, rm: base, idx: idx, isSIB: true})
			case mmmmm == 1 && pp == 1 && wBit == 1 && lBit == 0 && op == 0x6E && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vmovq_from_gpr", rd: reg, rm: rm})
			case mmmmm == 1 && pp == 1 && wBit == 1 && lBit == 0 && op == 0x7E && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vmovq_to_gpr", rd: rm, rn: reg})
			case mmmmm == 2 && pp == 1 && lBit == 1 && op == 0x59 && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpbroadcastq", rd: reg, rm: rm})
			case mmmmm == 1 && pp == 1 && lBit == 1 && op == 0xD4 && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpaddq", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 1 && pp == 1 && lBit == 1 && op == 0xFB && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpsubq", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 1 && pp == 1 && lBit == 1 && op == 0xDB && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpand", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 1 && pp == 1 && lBit == 1 && op == 0xDF && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpandn", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 1 && pp == 1 && lBit == 1 && op == 0xEB && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpor", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 1 && pp == 1 && lBit == 1 && op == 0xEF && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpxor", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 2 && pp == 1 && lBit == 1 && op == 0x29 && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpcmpeqq", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 2 && pp == 1 && lBit == 1 && op == 0x37 && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpcmpgtq", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 3 && pp == 1 && lBit == 1 && op == 0x39 && mod == 3:
				imm := code[pos]
				pos++
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vextracti128", rd: rm, rn: reg, imm: uint64(imm)})
			case mmmmm == 1 && pp == 1 && lBit == 0 && op == 0x6D && mod == 3:
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vpunpckhqdq128", rd: reg, rn: vvvv, rm: rm})
			case mmmmm == 3 && pp == 1 && lBit == 1 && op == 0x4B && mod == 3:
				imm := code[pos]
				pos++
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "vblendvpd", rd: reg, rn: vvvv, rm: rm, mask: imm >> 4})
			default:
				return nil, nil, fmt.Errorf("pc=%d unsupported VEX3 m=%d w=%d l=%d pp=%d op=%#02x mod=%d", start, mmmmm, wBit, lBit, pp, op, mod)
			}
			continue
		}

		// JMP rel32
		if b0 == 0xE9 {
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			pos += 5
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "jmp", target: pos + int(rel)})
			continue
		}
		// Jcc rel32
		if b0 == 0x0F && pos+6 <= len(code)-1 && code[pos+1] >= 0x80 && code[pos+1] <= 0x8F {
			cond := code[pos+1] & 0xF
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			pos += 6
			target := pos + int(rel)
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "jcc", cond: cond, target: target})
			// Record prologue skipVec target (MOV R9, 4; CMP R8, R9; JL skipVec) so
			// decoding stops right after the 4-row vector loop reduction.
			n := len(insts)
			if skipVecOff < 0 && cond == 0xC && n >= 3 &&
				insts[n-2].op == "cmp" && insts[n-2].rd == 8 && insts[n-2].rm == 9 &&
				insts[n-3].op == "mov_imm" && insts[n-3].rd == 9 && insts[n-3].imm == 4 {
				skipVecOff = target
			}
			continue
		}
		// REX scalar instructions
		if b0 < 0x40 || b0 > 0x4F {
			return nil, nil, fmt.Errorf("pc=%d unsupported byte %#02x", start, b0)
		}
		rexR := (b0 >> 2) & 1
		rexB := b0 & 1
		op := code[pos+1]
		pos += 2
		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			imm := binary.LittleEndian.Uint64(code[pos : pos+8])
			pos += 8
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "mov_imm", rd: rd, imm: imm})
			continue
		}
		m := code[pos]
		pos++
		mod := m >> 6
		reg := (rexR << 3) | ((m >> 3) & 7)
		rm := (rexB << 3) | (m & 7)
		switch op {
		case 0x01:
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "add", rd: rm, rm: reg})
		case 0x31:
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "xor", rd: rm, rm: reg})
		case 0x39:
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "cmp", rd: rm, rm: reg})
		case 0x85:
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "test", rd: rm, rm: reg})
		case 0x83:
			sub := (m >> 3) & 7
			imm := uint64(int64(int8(code[pos])))
			pos++
			if sub != 0 {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0x83 /%d", start, sub)
			}
			insts = append(insts, avx2Inst{pc: start, next: pos, op: "add_imm8", rd: rm, imm: imm})
		case 0x8B:
			if mod == 3 {
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "mov_rr", rd: reg, rm: rm})
			} else if mod == 2 {
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "load", rd: reg, rm: rm, disp: disp, isDisp: true})
			} else {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0x8B mod=%d", start, mod)
			}
		case 0x89:
			if mod == 3 {
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "mov_rr", rd: rm, rm: reg})
			} else if mod == 2 {
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				insts = append(insts, avx2Inst{pc: start, next: pos, op: "store", rd: reg, rm: rm, disp: disp, isDisp: true})
			} else {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0x89 mod=%d", start, mod)
			}
		default:
			return nil, nil, fmt.Errorf("pc=%d unsupported scalar opcode %#02x", start, op)
		}
	}
	return insts, offToIdx, nil
}

type avx2Val struct {
	tvVal
	hasConstOff bool
	constOff    int
}

type avx2State struct {
	pcCond   string
	regs     [16]avx2Val
	ymm      [16][4]string
	flags    tvFlags
	outCount string
	outSum   string
}

func liftAMD64AVX2Stream(c *smtCtx, code []byte, cols [MaxCols][]string, ptrArgsAddr string, ptrColAddr [MaxCols]string, rowCount, initOutCount, initOutSum string, want8 bool) (outCount, outSum string, used8 bool, err error) {
	insts, offToIdx, err := decodeAVX2Stream(code)
	if err != nil {
		return "", "", false, err
	}
	// Find prologue skipVec target (MOV R9, 4; CMP R8, R9; JL skipVec).
	skipVecIdx := -1
	for i := 2; i < len(insts); i++ {
		if insts[i].op == "jcc" && insts[i].cond == 0xC &&
			insts[i-1].op == "cmp" && insts[i-1].rd == 8 && insts[i-1].rm == 9 &&
			insts[i-2].op == "mov_imm" && insts[i-2].rd == 9 && insts[i-2].imm == 4 {
			ti, ok := offToIdx[insts[i].target]
			if !ok {
				ti = len(insts)
			}
			skipVecIdx = ti
			break
		}
	}
	if skipVecIdx < 0 {
		return "", "", false, fmt.Errorf("AMD64 AVX2 skipVec guard not found")
	}

	// Detect either 2x-unrolled 8-row loop (ADD RSI, 8; ... CMP R9, R8; JL) or 4-row loop.
	vec4HeadIdx, back4Idx := -1, -1
	vec8HeadIdx, back8Idx, skipVec8Idx, skipVec8TgtIdx, skipCleanup4Idx, skipCleanup4TgtIdx := -1, -1, -1, -1, -1, -1
	for i := 4; i < len(insts); i++ {
		ins := insts[i]
		if ins.op == "jcc" && ins.cond == 0xC && ins.target < ins.pc &&
			insts[i-4].op == "add_imm8" && insts[i-4].rd == 6 && insts[i-4].imm == 4 &&
			insts[i-3].op == "mov_rr" && insts[i-3].rd == 9 && insts[i-3].rm == 6 &&
			insts[i-2].op == "add_imm8" && insts[i-2].rd == 9 && insts[i-2].imm == 3 &&
			insts[i-1].op == "cmp" && insts[i-1].rd == 9 && insts[i-1].rm == 8 {
			ti, ok := offToIdx[ins.target]
			if !ok {
				return "", "", false, fmt.Errorf("vecHead target %d not on instruction boundary", ins.target)
			}
			vec4HeadIdx, back4Idx = ti, i
			break
		}
		if ins.op == "jcc" && ins.cond == 0xC && ins.target < ins.pc &&
			insts[i-4].op == "add_imm8" && insts[i-4].rd == 6 && insts[i-4].imm == 8 &&
			insts[i-3].op == "mov_rr" && insts[i-3].rd == 9 && insts[i-3].rm == 6 &&
			insts[i-2].op == "add_imm8" && insts[i-2].rd == 9 && insts[i-2].imm == 7 &&
			insts[i-1].op == "cmp" && insts[i-1].rd == 9 && insts[i-1].rm == 8 {
			ti, ok := offToIdx[ins.target]
			if !ok {
				return "", "", false, fmt.Errorf("vec8Head target %d not on instruction boundary", ins.target)
			}
			vec8HeadIdx, back8Idx = ti, i
			break
		}
	}
	if vec8HeadIdx >= 0 {
		used8 = true
		for i := 2; i < vec8HeadIdx; i++ {
			if insts[i].op == "jcc" && insts[i].cond == 0xC &&
				insts[i-1].op == "cmp" && insts[i-1].rd == 8 && insts[i-1].rm == 9 &&
				insts[i-2].op == "mov_imm" && insts[i-2].rd == 9 && insts[i-2].imm == 8 {
				ti, ok := offToIdx[insts[i].target]
				if !ok {
					return "", "", true, fmt.Errorf("skipVec8 target %d not on instruction boundary", insts[i].target)
				}
				skipVec8Idx, skipVec8TgtIdx = i, ti
				break
			}
		}
		for i := back8Idx + 1; i < skipVecIdx; i++ {
			if insts[i].op == "jcc" && insts[i].cond == 0xD &&
				insts[i-1].op == "cmp" && insts[i-1].rd == 9 && insts[i-1].rm == 8 &&
				insts[i-2].op == "add_imm8" && insts[i-2].rd == 9 && insts[i-2].imm == 3 &&
				insts[i-3].op == "mov_rr" && insts[i-3].rd == 9 && insts[i-3].rm == 6 {
				ti, ok := offToIdx[insts[i].target]
				if !ok {
					return "", "", true, fmt.Errorf("skipCleanup4 target %d not on instruction boundary", insts[i].target)
				}
				skipCleanup4Idx, skipCleanup4TgtIdx = i, ti
				break
			}
		}
		if skipVec8Idx < 0 || skipCleanup4Idx < 0 {
			return "", "", true, fmt.Errorf("AMD64 AVX2 8-row loop guards not found")
		}
	} else if vec4HeadIdx < 0 {
		return "", "", false, fmt.Errorf("AMD64 AVX2 4-row or 8-row loop not found")
	}
	if want8 && !used8 {
		return "", "", false, nil
	}

	st := &avx2State{
		pcCond:   "true",
		flags:    tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		outCount: initOutCount,
		outSum:   initOutSum,
	}
	for r := range 16 {
		st.regs[r] = avx2Val{tvVal: bvVal(bvZero)}
	}
	for y := range 16 {
		st.ymm[y] = [4]string{bvZero, bvZero, bvZero, bvZero}
	}
	st.regs[7] = avx2Val{tvVal: tvVal{kind: ptrArgs, bv: ptrArgsAddr}}

	execOne := func(ins avx2Inst) error {
		switch ins.op {
		case "vzeroupper":
		case "mov_imm":
			st.regs[ins.rd] = avx2Val{tvVal: bvVal(bvLit(ins.imm)), hasConstOff: true, constOff: int(int64(ins.imm))}
		case "mov_rr":
			st.regs[ins.rd] = st.regs[ins.rm]
		case "add":
			a, b := st.regs[ins.rd].bv, st.regs[ins.rm].bv
			st.flags = c.addFlagsX64(a, b)
			hasOff := st.regs[ins.rd].hasConstOff && st.regs[ins.rm].hasConstOff
			off := 0
			if hasOff {
				off = st.regs[ins.rd].constOff + st.regs[ins.rm].constOff
			}
			st.regs[ins.rd] = avx2Val{tvVal: bvVal(c.bvAdd(a, b)), hasConstOff: hasOff, constOff: off}
		case "add_imm8":
			a := st.regs[ins.rd]
			st.flags = c.addFlagsX64(a.bv, bvLit(ins.imm))
			off := 0
			if a.hasConstOff {
				off = a.constOff + int(int8(ins.imm))
			}
			st.regs[ins.rd] = avx2Val{
				tvVal:       tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: c.bvAdd(a.bv, bvLit(ins.imm))},
				hasConstOff: a.hasConstOff,
				constOff:    off,
			}
		case "xor":
			r := c.bvXor(st.regs[ins.rd].bv, st.regs[ins.rm].bv)
			st.flags = c.logicFlagsX64(r)
			hasOff := ins.rd == ins.rm
			st.regs[ins.rd] = avx2Val{tvVal: bvVal(r), hasConstOff: hasOff, constOff: 0}
		case "cmp":
			st.flags = c.subFlagsX64(st.regs[ins.rd].bv, st.regs[ins.rm].bv)
		case "test":
			st.flags = c.logicFlagsX64(c.bvAnd(st.regs[ins.rd].bv, st.regs[ins.rm].bv))
		case "load":
			if st.regs[ins.rm].kind != ptrArgs {
				return fmt.Errorf("pc=%d AVX2 load from non-args kind %d", ins.pc, st.regs[ins.rm].kind)
			}
			switch {
			case ins.disp == offRowCount:
				st.regs[ins.rd] = avx2Val{tvVal: bvVal(rowCount)}
			case ins.disp == offOutCount:
				st.regs[ins.rd] = avx2Val{tvVal: bvVal(st.outCount)}
			case ins.disp == offOutSum:
				st.regs[ins.rd] = avx2Val{tvVal: bvVal(st.outSum)}
			case ins.disp >= offCols && ins.disp < offColNulls && (ins.disp-offCols)%8 == 0:
				idx := int((ins.disp - offCols) / 8)
				st.regs[ins.rd] = avx2Val{tvVal: tvVal{kind: ptrCol, ptrIdx: idx, bv: ptrColAddr[idx]}}
			default:
				return fmt.Errorf("pc=%d unsupported AVX2 args load disp %d", ins.pc, ins.disp)
			}
		case "vmovdqu_load":
			base := st.regs[ins.rm]
			if base.kind != ptrCol {
				return fmt.Errorf("pc=%d VMOVDQU load from non-col kind %d", ins.pc, base.kind)
			}
			idxReg := st.regs[ins.idx]
			if !idxReg.hasConstOff || idxReg.constOff < 0 || idxReg.constOff+4 > len(cols[base.ptrIdx]) {
				return fmt.Errorf("pc=%d VMOVDQU load invalid offset hasConst=%v off=%d len=%d", ins.pc, idxReg.hasConstOff, idxReg.constOff, len(cols[base.ptrIdx]))
			}
			for l := range 4 {
				st.ymm[ins.rd][l] = cols[base.ptrIdx][idxReg.constOff+l]
			}
		case "vmovq_from_gpr":
			st.ymm[ins.rd] = [4]string{st.regs[ins.rm].bv, bvZero, bvZero, bvZero}
		case "vmovq_to_gpr":
			st.regs[ins.rd] = avx2Val{tvVal: bvVal(st.ymm[ins.rn][0])}
		case "vpbroadcastq":
			v := st.ymm[ins.rm][0]
			st.ymm[ins.rd] = [4]string{v, v, v, v}
		case "vpaddq":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvAdd(st.ymm[ins.rn][l], st.ymm[ins.rm][l])
			}
		case "vpsubq":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvSub(st.ymm[ins.rn][l], st.ymm[ins.rm][l])
			}
		case "vpand":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvAnd(st.ymm[ins.rn][l], st.ymm[ins.rm][l])
			}
		case "vpandn":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvAnd(c.bvNot(st.ymm[ins.rn][l]), st.ymm[ins.rm][l])
			}
		case "vpor":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvOr(st.ymm[ins.rn][l], st.ymm[ins.rm][l])
			}
		case "vpxor":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvXor(st.ymm[ins.rn][l], st.ymm[ins.rm][l])
			}
		case "vpcmpeqq":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvCmpMask(fmt.Sprintf("(= %s %s)", st.ymm[ins.rn][l], st.ymm[ins.rm][l]))
			}
		case "vpcmpgtq":
			for l := range 4 {
				st.ymm[ins.rd][l] = c.bvCmpMask(fmt.Sprintf("(bvsgt %s %s)", st.ymm[ins.rn][l], st.ymm[ins.rm][l]))
			}
		case "vextracti128":
			if (ins.imm & 1) == 0 {
				st.ymm[ins.rd] = [4]string{st.ymm[ins.rn][0], st.ymm[ins.rn][1], bvZero, bvZero}
			} else {
				st.ymm[ins.rd] = [4]string{st.ymm[ins.rn][2], st.ymm[ins.rn][3], bvZero, bvZero}
			}
		case "vpunpckhqdq128":
			st.ymm[ins.rd] = [4]string{st.ymm[ins.rn][1], st.ymm[ins.rm][1], bvZero, bvZero}
		case "vblendvpd":
			for l := range 4 {
				cond := c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(st.ymm[ins.mask][l])))
				st.ymm[ins.rd][l] = c.iteBV(cond, st.ymm[ins.rm][l], st.ymm[ins.rn][l])
			}
		case "jcc":
			// Prologue/loop guards are steered explicitly below.
		default:
			return fmt.Errorf("pc=%d unsupported AVX2 op %s", ins.pc, ins.op)
		}
		return nil
	}

	if used8 {
		if want8 {
			// Execute prologue -> 1 iteration of 8-row loop (RSI=0, R11=4) -> fold dual accs -> skipCleanup4 -> reduce.
			for i := 0; i < back8Idx; i++ {
				if err := execOne(insts[i]); err != nil {
					return "", "", true, err
				}
			}
			for i := back8Idx + 1; i < skipCleanup4Idx; i++ {
				if err := execOne(insts[i]); err != nil {
					return "", "", true, err
				}
			}
			for i := skipCleanup4TgtIdx; i < skipVecIdx; i++ {
				if err := execOne(insts[i]); err != nil {
					return "", "", true, err
				}
			}
		} else {
			// Execute prologue -> skipVec8 -> fold dual accs -> 4-row cleanup (RSI=0..3) -> reduce.
			for i := 0; i < skipVec8Idx; i++ {
				if err := execOne(insts[i]); err != nil {
					return "", "", true, err
				}
			}
			for i := skipVec8TgtIdx; i < skipVecIdx; i++ {
				if err := execOne(insts[i]); err != nil {
					return "", "", true, err
				}
			}
		}
	} else {
		// Legacy 4-row loop path.
		for i := 0; i < back4Idx; i++ {
			if err := execOne(insts[i]); err != nil {
				return "", "", false, err
			}
		}
		for i := back4Idx + 1; i < skipVecIdx; i++ {
			if err := execOne(insts[i]); err != nil {
				return "", "", false, err
			}
		}
	}
	return st.regs[0].bv, st.regs[10].bv, used8, nil // RAX=rCnt, R10=rSum
}

func liftAMD64AVX24Row(c *smtCtx, code []byte, inp *simdTVInputs) (outCount, outSum string, err error) {
	var cols [MaxCols][]string
	for col := range MaxCols {
		cols[col] = inp.cols[col][:]
	}
	cnt, sum, _, err := liftAMD64AVX2Stream(c, code, cols, inp.ptrArgsAddr, inp.ptrColAddr, inp.rowCount, inp.initOutCount, inp.initOutSum, false)
	return cnt, sum, err
}

func liftAMD64AVX28Row(c *smtCtx, code []byte, inp *simdTVInputs8) (outCount, outSum string, used8 bool, err error) {
	var cols [MaxCols][]string
	for col := range MaxCols {
		cols[col] = inp.cols[col][:]
	}
	return liftAMD64AVX2Stream(c, code, cols, inp.ptrArgsAddr, inp.ptrColAddr, inp.rowCount, inp.initOutCount, inp.initOutSum, true)
}

func TestTVSIMDAMD64AVX2(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping AMD64 AVX2 SMT translation validation under -short")
	}
	z3Path := findZ3SIMD(t)
	cases := neonAVX2Cases(false)
	validated := 0
	for _, tc := range cases {
		vp, err := VerifyIR(tc.prog)
		if err != nil {
			t.Fatalf("[%s] VerifyIR: %v", tc.name, err)
		}
		code, err := vp.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("[%s] EmitAMD64AVX2: %v", tc.name, err)
		}
		c := newSMTCtx()
		inp := newSIMDTVInputs(c, tc.prog)
		wantCnt, wantSum, err := liftIR4Rows(c, tc.prog, inp)
		if err != nil {
			t.Fatalf("[%s] liftIR4Rows: %v", tc.name, err)
		}
		gotCnt, gotSum, err := liftAMD64AVX24Row(c, code, inp)
		if err != nil {
			t.Fatalf("[%s] liftAMD64AVX24Row: %v", tc.name, err)
		}
		goal := fmt.Sprintf("(not (= %s %s))", gotCnt, wantCnt)
		if tc.prog.Sink == SinkSumI64 {
			goal = fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", gotCnt, wantCnt, gotSum, wantSum)
		}
		assertUNSAT(t, z3Path, "avx2/"+tc.name, c, goal)

		// Also verify the 2x-unrolled 8-row main loop when emitted.
		c8 := newSMTCtx()
		inp8 := newSIMDTVInputs8(c8, tc.prog)
		wantCnt8, wantSum8, err := liftIR8Rows(c8, tc.prog, inp8)
		if err != nil {
			t.Fatalf("[%s] liftIR8Rows: %v", tc.name, err)
		}
		gotCnt8, gotSum8, used8, err := liftAMD64AVX28Row(c8, code, inp8)
		if err != nil {
			t.Fatalf("[%s] liftAMD64AVX28Row: %v", tc.name, err)
		}
		if used8 {
			goal8 := fmt.Sprintf("(not (= %s %s))", gotCnt8, wantCnt8)
			if tc.prog.Sink == SinkSumI64 {
				goal8 = fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", gotCnt8, wantCnt8, gotSum8, wantSum8)
			}
			assertUNSAT(t, z3Path, "avx2_8row/"+tc.name, c8, goal8)
		}
		validated++
	}
	t.Logf("AMD64 AVX2 SMT translation validation: %d/%d kernels proved UNSAT across all 2^64 inputs per lane", validated, len(cases))
}

// ============================================================================
// 3. Int128 Symbolic Translation Validation (ARM64 & AMD64)
// ============================================================================

type i128TVInputs struct {
	ptrArgsAddr  string
	ptrColAddr   string
	xLo, xHi     string
	aLo, aHi     string
	bLo, bHi     string
	rowCount     string
	initOutCount string
	initSumLo    string
	initSumHi    string
}

func newI128TVInputs(c *smtCtx) *i128TVInputs {
	nonNull := func(name string) string {
		s := c.declBV64(name)
		c.assertExpr(fmt.Sprintf("(distinct %s %s)", s, bvZero))
		return s
	}
	inp := &i128TVInputs{
		ptrArgsAddr:  nonNull("i128_ptr_args"),
		ptrColAddr:   nonNull("i128_ptr_col"),
		xLo:          c.declBV64("x_lo"),
		xHi:          c.declBV64("x_hi"),
		aLo:          c.declBV64("a_lo"),
		aHi:          c.declBV64("a_hi"),
		bLo:          c.declBV64("b_lo"),
		bHi:          c.declBV64("b_hi"),
		rowCount:     c.declBV64("row_count"),
		initOutCount: c.declBV64("init_out_count"),
		initSumLo:    c.declBV64("init_sum_lo"),
		initSumHi:    c.declBV64("init_sum_hi"),
	}
	c.assertExpr(fmt.Sprintf("(bvult %s %s)", bvZero, inp.rowCount))
	return inp
}

func liftI128Spec(c *smtCtx, q Int128Query, inp *i128TVInputs) (wantCount, wantSum128 string) {
	x128 := c.defBVN(128, fmt.Sprintf("(concat %s %s)", inp.xHi, inp.xLo))
	a128 := c.defBVN(128, fmt.Sprintf("(concat %s %s)", inp.aHi, inp.aLo))
	b128 := c.defBVN(128, fmt.Sprintf("(concat %s %s)", inp.bHi, inp.bLo))
	sum128 := c.defBVN(128, fmt.Sprintf("(concat %s %s)", inp.initSumHi, inp.initSumLo))

	var match string
	switch q.Op {
	case Int128OpNone:
		match = "true"
	case Int128OpEq:
		match = c.bEq(x128, a128)
	case Int128OpNe:
		match = c.bNe(x128, a128)
	case Int128OpLt:
		if q.Unsigned {
			match = c.defBool(fmt.Sprintf("(bvult %s %s)", x128, a128))
		} else {
			match = c.defBool(fmt.Sprintf("(bvslt %s %s)", x128, a128))
		}
	case Int128OpGe:
		if q.Unsigned {
			match = c.defBool(fmt.Sprintf("(bvuge %s %s)", x128, a128))
		} else {
			match = c.defBool(fmt.Sprintf("(bvsge %s %s)", x128, a128))
		}
	case Int128OpBetween:
		if q.Unsigned {
			match = c.defBool(fmt.Sprintf("(and (bvuge %s %s) (bvuge %s %s))", x128, a128, b128, x128))
		} else {
			match = c.defBool(fmt.Sprintf("(and (bvsge %s %s) (bvsge %s %s))", x128, a128, b128, x128))
		}
	default:
		panic(fmt.Sprintf("unsupported Int128 op %d", q.Op))
	}
	wantCount = c.iteBV(match, c.bvAdd(inp.initOutCount, bvOne), inp.initOutCount)
	wantSum128 = c.defBVN(128, fmt.Sprintf("(ite %s (bvadd %s %s) %s)", match, sum128, x128, sum128))
	return wantCount, wantSum128
}

type i128Val struct {
	bv     string
	isArgs bool
	isCol  bool
	colOff uint32
}

type i128State struct {
	pcCond   string
	regs     [16]i128Val
	flags    tvFlags
	outCount string
	outSumLo string
	outSumHi string
}

func (s *i128State) clonePtr() *i128State {
	cp := *s
	return &cp
}

func (c *smtCtx) mergeI128State(dst, src *i128State) *i128State {
	if dst == nil {
		return src.clonePtr()
	}
	if src == nil {
		return dst
	}
	u := src.pcCond
	out := &i128State{
		pcCond:   c.bOr(dst.pcCond, u),
		flags:    c.iteFlags(u, src.flags, dst.flags),
		outCount: c.iteBV(u, src.outCount, dst.outCount),
		outSumLo: c.iteBV(u, src.outSumLo, dst.outSumLo),
		outSumHi: c.iteBV(u, src.outSumHi, dst.outSumHi),
	}
	for r := range 16 {
		out.regs[r] = i128Val{
			bv:     c.iteBV(u, src.regs[r].bv, dst.regs[r].bv),
			isArgs: src.regs[r].isArgs && dst.regs[r].isArgs,
			isCol:  src.regs[r].isCol && dst.regs[r].isCol,
			colOff: src.regs[r].colOff,
		}
	}
	return out
}

func liftARM64Int128(c *smtCtx, words []uint32, inp *i128TVInputs) (outCount, outSum128 string, err error) {
	if len(words) == 0 || words[len(words)-1] != 0xD65F03C0 {
		return "", "", fmt.Errorf("ARM64 Int128 stream missing RET")
	}
	// Find outer loop back branch (ADD X1, X1, #1; CMP X1, X2; B.LT).
	loopHead, backBranch, err := findARM64ScalarLoop(words)
	if err != nil {
		return "", "", err
	}
	readReg := func(st *i128State, r uint32) i128Val {
		if r == 31 {
			return i128Val{bv: bvZero}
		}
		return st.regs[r]
	}
	st := &i128State{
		pcCond:   "true",
		flags:    tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		outCount: inp.initOutCount,
		outSumLo: inp.initSumLo,
		outSumHi: inp.initSumHi,
	}
	for r := range 16 {
		st.regs[r] = i128Val{bv: bvZero}
	}
	st.regs[0] = i128Val{bv: inp.ptrArgsAddr, isArgs: true}

	pending := map[int]*i128State{0: st}
	var exitSt *i128State
	for pc := 0; pc <= backBranch; pc++ {
		cur, ok := pending[pc]
		if !ok || cur.pcCond == "false" {
			continue
		}
		if pc == backBranch {
			exitSt = c.mergeI128State(exitSt, cur)
			continue
		}
		w := words[pc]
		rd, rn, rm := w&31, (w>>5)&31, (w>>16)&31
		fallPC, takenPC := pc+1, -1
		var fallSt, takenSt *i128State = cur, nil

		switch {
		case (w & 0xFF800000) == 0xD2800000: // MOVZ
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			cur.regs[rd] = i128Val{bv: bvLit(imm16 << hw)}
		case (w & 0xFFC00000) == 0x91000000: // ADD imm12
			imm12 := uint64((w >> 10) & 0xFFF)
			a := readReg(cur, rn)
			cur.regs[rd] = i128Val{bv: c.bvAdd(a.bv, bvLit(imm12)), isArgs: a.isArgs, isCol: a.isCol, colOff: a.colOff + uint32(imm12)}
		case (w & 0xFFC00000) == 0xF1000000: // SUBS XZR, Xn, #imm12
			imm12 := uint64((w >> 10) & 0xFFF)
			cur.flags = c.subFlagsARM64(readReg(cur, rn).bv, bvLit(imm12))
		case (w & 0xFFC00000) == 0xD3400000: // UBFM (LSL #4)
			immr, imms := decodeARM64BitmaskUBFM(w)
			a := readReg(cur, rn).bv
			if imms == 63 {
				cur.regs[rd] = i128Val{bv: c.bvLShr(a, bvLit(uint64(immr)))}
			} else {
				cur.regs[rd] = i128Val{bv: c.bvShl(a, bvLit(uint64(64-immr)))}
			}
		case (w & 0xFFE0FC00) == 0x8B000000: // ADD reg
			a, b := readReg(cur, rn), readReg(cur, rm)
			cur.regs[rd] = i128Val{bv: c.bvAdd(a.bv, b.bv), isCol: a.isCol != b.isCol}
		case (w & 0xFFE0FC00) == 0xAB000000: // ADDS
			a, b := readReg(cur, rn).bv, readReg(cur, rm).bv
			cur.flags = c.addFlagsARM64(a, b)
			if rd != 31 {
				cur.regs[rd] = i128Val{bv: c.bvAdd(a, b)}
			}
		case (w & 0xFFE0FC00) == 0xBA000000: // ADCS
			r, fl := c.adcFlagsARM64(readReg(cur, rn).bv, readReg(cur, rm).bv, cur.flags.cf)
			cur.flags = fl
			if rd != 31 {
				cur.regs[rd] = i128Val{bv: r}
			}
		case (w & 0xFFE0FC00) == 0xCB000000: // SUB reg
			cur.regs[rd] = i128Val{bv: c.bvSub(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE0FC00) == 0xEB000000: // SUBS
			a, b := readReg(cur, rn).bv, readReg(cur, rm).bv
			cur.flags = c.subFlagsARM64(a, b)
			if rd != 31 {
				cur.regs[rd] = i128Val{bv: c.bvSub(a, b)}
			}
		case (w & 0xFFE0FC00) == 0xFA000000: // SBCS
			r, fl := c.sbcFlagsARM64(readReg(cur, rn).bv, readReg(cur, rm).bv, cur.flags.cf)
			cur.flags = fl
			if rd != 31 {
				cur.regs[rd] = i128Val{bv: r}
			}
		case (w & 0xFFE0FC00) == 0x8A000000: // AND
			cur.regs[rd] = i128Val{bv: c.bvAnd(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE0FC00) == 0xAA000000: // ORR
			cur.regs[rd] = i128Val{bv: c.bvOr(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE0FC00) == 0xCA000000: // EOR
			cur.regs[rd] = i128Val{bv: c.bvXor(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE00C00) == 0x9A800400: // CSINC / CSET
			cond := (w >> 12) & 15
			cb, cerr := c.evalARM64Cond(cur.flags, cond)
			if cerr != nil {
				return "", "", cerr
			}
			cur.regs[rd] = i128Val{bv: c.iteBV(cb, readReg(cur, rn).bv, c.bvAdd(readReg(cur, rm).bv, bvOne))}
		case (w & 0xFFC00000) == 0xF9400000: // LDR Xt, [Xn, #uimm*8]
			off := uint32(((w >> 10) & 0xFFF) << 3)
			base := readReg(cur, rn)
			if base.isArgs {
				switch off {
				case offI128RowCount:
					cur.regs[rd] = i128Val{bv: inp.rowCount}
				case offI128ColPtr:
					cur.regs[rd] = i128Val{bv: inp.ptrColAddr, isCol: true}
				case offI128HasNull:
					cur.regs[rd] = i128Val{bv: bvZero}
				case offI128ParamALo:
					cur.regs[rd] = i128Val{bv: inp.aLo}
				case offI128ParamAHi:
					cur.regs[rd] = i128Val{bv: inp.aHi}
				case offI128ParamBLo:
					cur.regs[rd] = i128Val{bv: inp.bLo}
				case offI128ParamBHi:
					cur.regs[rd] = i128Val{bv: inp.bHi}
				case offI128OutCount:
					cur.regs[rd] = i128Val{bv: cur.outCount}
				case offI128OutSumLo:
					cur.regs[rd] = i128Val{bv: cur.outSumLo}
				case offI128OutSumHi:
					cur.regs[rd] = i128Val{bv: cur.outSumHi}
				default:
					return "", "", fmt.Errorf("pc=%d unsupported int128Args LDR off=%d", pc, off)
				}
			} else if base.isCol {
				if base.colOff+off == 0 {
					cur.regs[rd] = i128Val{bv: inp.xLo}
				} else if base.colOff+off == 8 {
					cur.regs[rd] = i128Val{bv: inp.xHi}
				} else {
					return "", "", fmt.Errorf("pc=%d unexpected Int128 col load off=%d", pc, base.colOff+off)
				}
			} else {
				return "", "", fmt.Errorf("pc=%d Int128 LDR from untagged reg X%d", pc, rn)
			}
		case (w & 0xFFC00000) == 0xF9000000: // STR Xt, [Xn, #uimm*8]
			off := uint32(((w >> 10) & 0xFFF) << 3)
			base := readReg(cur, rn)
			if !base.isArgs {
				return "", "", fmt.Errorf("pc=%d Int128 STR to non-args reg X%d", pc, rn)
			}
			switch off {
			case offI128OutCount:
				cur.outCount = readReg(cur, rd).bv
			case offI128OutSumLo:
				cur.outSumLo = readReg(cur, rd).bv
			case offI128OutSumHi:
				cur.outSumHi = readReg(cur, rd).bv
			default:
				return "", "", fmt.Errorf("pc=%d unsupported int128Args STR off=%d", pc, off)
			}
		case (w & 0xFF000000) == 0xB4000000: // CBZ
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if pc < loopHead && rd == 2 {
				// Skip earlyRet when rowCount == 0.
				fallSt = cur
				break
			}
			rv := readReg(cur, rd).bv
			if rv == bvZero {
				fallSt = nil
				takenSt = cur
				takenPC = target
				break
			}
			cb := c.defBool(fmt.Sprintf("(= %s %s)", rv, bvZero))
			takenSt = cur.clonePtr()
			takenSt.pcCond = c.bAnd(cur.pcCond, cb)
			takenPC = target
			fallSt.pcCond = c.bAnd(cur.pcCond, c.bNot(cb))
		default:
			return "", "", fmt.Errorf("pc=%d unsupported ARM64 Int128 opcode %#08x", pc, w)
		}
		if pc+1 == loopHead && fallSt != nil {
			fallSt.pcCond = "true"
			fallSt.regs[1] = i128Val{bv: bvZero}
		}
		if fallSt != nil && fallPC > pc && fallPC <= backBranch {
			pending[fallPC] = c.mergeI128State(pending[fallPC], fallSt)
		}
		if takenSt != nil && takenPC > pc && takenPC <= backBranch {
			pending[takenPC] = c.mergeI128State(pending[takenPC], takenSt)
		}
	}
	if exitSt == nil {
		return "", "", fmt.Errorf("ARM64 Int128 loop produced no exit state")
	}
	outSum128 = c.defBVN(128, fmt.Sprintf("(concat %s %s)", exitSt.outSumHi, exitSt.outSumLo))
	return exitSt.outCount, outSum128, nil
}

type x64ExtInst struct {
	pc, next int
	op       string
	rd, rm   uint8
	idx      uint8
	imm      uint64
	disp     uint32
	cond     uint8
	target   int
	isDisp   bool
	isSIB    bool
}

func decodeX64ExtStream(code []byte) ([]x64ExtInst, map[int]int, error) {
	if len(code) == 0 || code[len(code)-1] != 0xC3 {
		return nil, nil, fmt.Errorf("AMD64 stream missing trailing RET")
	}
	var insts []x64ExtInst
	offToIdx := make(map[int]int)
	pos := 0
	for pos < len(code)-1 {
		start := pos
		offToIdx[start] = len(insts)
		b0 := code[pos]
		if b0 == 0xE9 {
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			pos += 5
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "jmp", target: pos + int(rel)})
			continue
		}
		if b0 == 0x0F && pos+6 <= len(code)-1 && code[pos+1] >= 0x80 && code[pos+1] <= 0x8F {
			cond := code[pos+1] & 0xF
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			pos += 6
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "jcc", cond: cond, target: pos + int(rel)})
			continue
		}
		if b0 < 0x40 || b0 > 0x4F {
			return nil, nil, fmt.Errorf("pc=%d unsupported byte %#02x", start, b0)
		}
		rexW := (b0 >> 3) & 1
		rexR := (b0 >> 2) & 1
		rexX := (b0 >> 1) & 1
		rexB := b0 & 1
		op := code[pos+1]
		pos += 2
		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			imm := binary.LittleEndian.Uint64(code[pos : pos+8])
			pos += 8
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "mov_imm", rd: rd, imm: imm})
			continue
		}
		if op == 0x0F {
			op2 := code[pos]
			m := code[pos+1]
			pos += 2
			mod := m >> 6
			reg := (rexR << 3) | ((m >> 3) & 7)
			rm := (rexB << 3) | (m & 7)
			switch {
			case op2 >= 0x40 && op2 <= 0x4F && mod == 3:
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "cmov", cond: op2 & 0xF, rd: reg, rm: rm})
			case op2 >= 0x90 && op2 <= 0x9F && mod == 3:
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "setcc", cond: op2 & 0xF, rd: rm})
			case op2 == 0xB6 && mod == 3:
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "movzx8", rd: reg, rm: rm})
			case op2 == 0xB6 && mod == 0 && (m&7) == 4:
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "load_zx_byte_sib", rd: reg, rm: base, idx: idx, isSIB: true})
			default:
				return nil, nil, fmt.Errorf("pc=%d unsupported 0F %#02x mod=%d", start, op2, mod)
			}
			continue
		}
		m := code[pos]
		pos++
		mod := m >> 6
		reg := (rexR << 3) | ((m >> 3) & 7)
		rm := (rexB << 3) | (m & 7)
		switch op {
		case 0x01:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "add", rd: rm, rm: reg})
		case 0x11:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "adc", rd: rm, rm: reg})
		case 0x09:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "or", rd: rm, rm: reg})
		case 0x19:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "sbb", rd: rm, rm: reg})
		case 0x21:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "and", rd: rm, rm: reg})
		case 0x29:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "sub", rd: rm, rm: reg})
		case 0x31:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "xor", rd: rm, rm: reg})
		case 0x39:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "cmp", rd: rm, rm: reg})
		case 0x85:
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "test", rd: rm, rm: reg})
		case 0x83:
			sub := (m >> 3) & 7
			imm := uint64(int64(int8(code[pos])))
			pos++
			switch sub {
			case 0:
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "add_imm8", rd: rm, imm: imm})
			case 5:
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "sub_imm8", rd: rm, imm: imm})
			case 7:
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "cmp_imm8", rd: rm, imm: imm})
			default:
				return nil, nil, fmt.Errorf("pc=%d unsupported 0x83 /%d", start, sub)
			}
		case 0xC1:
			sub := (m >> 3) & 7
			imm := uint64(code[pos])
			pos++
			opName := map[uint8]string{4: "shl_imm", 5: "shr_imm"}[sub]
			if opName == "" {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0xC1 /%d", start, sub)
			}
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: opName, rd: rm, imm: imm})
		case 0xD3:
			sub := (m >> 3) & 7
			opName := map[uint8]string{4: "shl_cl", 5: "shr_cl"}[sub]
			if opName == "" {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0xD3 /%d", start, sub)
			}
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: opName, rd: rm})
		case 0xF7:
			sub := (m >> 3) & 7
			if sub != 3 {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0xF7 /%d", start, sub)
			}
			insts = append(insts, x64ExtInst{pc: start, next: pos, op: "neg", rd: rm})
		case 0x8B:
			if mod == 3 {
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "mov_rr", rd: reg, rm: rm})
			} else if mod == 1 {
				disp := uint32(int32(int8(code[pos])))
				pos++
				opName := "load_q"
				if rexW == 0 {
					opName = "load_w"
				}
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: opName, rd: reg, rm: rm, disp: disp, isDisp: true})
			} else if mod == 2 {
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "load_q", rd: reg, rm: rm, disp: disp, isDisp: true})
			} else if mod == 0 && (m&7) == 4 {
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "load_idx8_sib", rd: reg, rm: base, idx: idx, isSIB: true})
			} else {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0x8B mod=%d", start, mod)
			}
		case 0x89:
			if mod == 3 {
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "mov_rr", rd: rm, rm: reg})
			} else if mod == 2 {
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				insts = append(insts, x64ExtInst{pc: start, next: pos, op: "store", rd: reg, rm: rm, disp: disp, isDisp: true})
			} else {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0x89 mod=%d", start, mod)
			}
		default:
			return nil, nil, fmt.Errorf("pc=%d unsupported x64 opcode %#02x", start, op)
		}
	}
	return insts, offToIdx, nil
}

func liftAMD64Int128(c *smtCtx, code []byte, inp *i128TVInputs) (outCount, outSum128 string, err error) {
	insts, offToIdx, err := decodeX64ExtStream(code)
	if err != nil {
		return "", "", err
	}
	loopHeadIdx, backIdx := -1, -1
	for i := len(insts) - 1; i >= 2; i-- {
		ins := insts[i]
		if ins.op == "jcc" && ins.cond == 0xC && ins.target < ins.pc &&
			insts[i-2].op == "add_imm8" && insts[i-2].rd == 6 && insts[i-2].imm == 1 &&
			insts[i-1].op == "cmp" && insts[i-1].rd == 6 && insts[i-1].rm == 8 {
			ti, ok := offToIdx[ins.target]
			if !ok {
				return "", "", fmt.Errorf("AMD64 Int128 back branch target invalid")
			}
			loopHeadIdx, backIdx = ti, i
			break
		}
	}
	if loopHeadIdx < 0 {
		return "", "", fmt.Errorf("AMD64 Int128 loop not found")
	}

	st := &i128State{
		pcCond:   "true",
		flags:    tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		outCount: inp.initOutCount,
		outSumLo: inp.initSumLo,
		outSumHi: inp.initSumHi,
	}
	for r := range 16 {
		st.regs[r] = i128Val{bv: bvZero}
	}
	st.regs[7] = i128Val{bv: inp.ptrArgsAddr, isArgs: true}

	pending := map[int]*i128State{0: st}
	var exitSt *i128State
	for i := 0; i <= backIdx; i++ {
		cur, ok := pending[i]
		if !ok || cur.pcCond == "false" {
			continue
		}
		if i == backIdx {
			exitSt = c.mergeI128State(exitSt, cur)
			continue
		}
		ins := insts[i]
		fallIdx, takenIdx := i+1, -1
		var fallSt, takenSt *i128State = cur, nil
		switch ins.op {
		case "mov_imm":
			cur.regs[ins.rd] = i128Val{bv: bvLit(ins.imm)}
		case "mov_rr":
			cur.regs[ins.rd] = cur.regs[ins.rm]
		case "add":
			a, b := cur.regs[ins.rd], cur.regs[ins.rm]
			cur.flags = c.addFlagsX64(a.bv, b.bv)
			cur.regs[ins.rd] = i128Val{bv: c.bvAdd(a.bv, b.bv), isCol: a.isCol != b.isCol}
		case "adc":
			r, fl := c.adcFlagsX64(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv, cur.flags.cf)
			cur.flags = fl
			cur.regs[ins.rd] = i128Val{bv: r}
		case "sub":
			a, b := cur.regs[ins.rd].bv, cur.regs[ins.rm].bv
			cur.flags = c.subFlagsX64(a, b)
			cur.regs[ins.rd] = i128Val{bv: c.bvSub(a, b)}
		case "sbb":
			r, fl := c.sbbFlagsX64(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv, cur.flags.cf)
			cur.flags = fl
			cur.regs[ins.rd] = i128Val{bv: r}
		case "and":
			r := c.bvAnd(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
			cur.flags = c.logicFlagsX64(r)
			cur.regs[ins.rd] = i128Val{bv: r}
		case "or":
			r := c.bvOr(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
			cur.flags = c.logicFlagsX64(r)
			cur.regs[ins.rd] = i128Val{bv: r}
		case "xor":
			r := c.bvXor(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
			cur.flags = c.logicFlagsX64(r)
			cur.regs[ins.rd] = i128Val{bv: r}
		case "cmp":
			cur.flags = c.subFlagsX64(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
		case "test":
			r := c.bvAnd(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
			if r == bvZero {
				cur.flags = tvFlags{z: "true", n: "false", cf: "false", v: "false"}
			} else {
				cur.flags = c.logicFlagsX64(r)
			}
		case "neg":
			a := cur.regs[ins.rd].bv
			cur.flags = c.subFlagsX64(bvZero, a)
			cur.regs[ins.rd] = i128Val{bv: c.bvNeg(a)}
		case "add_imm8":
			a := cur.regs[ins.rd]
			cur.flags = c.addFlagsX64(a.bv, bvLit(ins.imm))
			cur.regs[ins.rd] = i128Val{bv: c.bvAdd(a.bv, bvLit(ins.imm)), isArgs: a.isArgs, isCol: a.isCol}
		case "shl_imm":
			cur.regs[ins.rd] = i128Val{bv: c.bvShl(cur.regs[ins.rd].bv, bvLit(ins.imm))}
		case "setcc":
			cb, cerr := c.evalX64Cond(cur.flags, ins.cond)
			if cerr != nil {
				return "", "", cerr
			}
			lowCleared := c.bvAnd(cur.regs[ins.rd].bv, bvLit(^uint64(0xFF)))
			cur.regs[ins.rd] = i128Val{bv: c.bvOr(lowCleared, c.boolBV(cb))}
		case "movzx8":
			cur.regs[ins.rd] = i128Val{bv: c.bvAnd(cur.regs[ins.rm].bv, bvLit(0xFF))}
		case "load_q":
			base := cur.regs[ins.rm]
			if base.isArgs {
				switch ins.disp {
				case offI128RowCount:
					cur.regs[ins.rd] = i128Val{bv: inp.rowCount}
				case offI128ColPtr:
					cur.regs[ins.rd] = i128Val{bv: inp.ptrColAddr, isCol: true}
				case offI128HasNull:
					cur.regs[ins.rd] = i128Val{bv: bvZero}
				case offI128ParamALo:
					cur.regs[ins.rd] = i128Val{bv: inp.aLo}
				case offI128ParamAHi:
					cur.regs[ins.rd] = i128Val{bv: inp.aHi}
				case offI128ParamBLo:
					cur.regs[ins.rd] = i128Val{bv: inp.bLo}
				case offI128ParamBHi:
					cur.regs[ins.rd] = i128Val{bv: inp.bHi}
				case offI128OutCount:
					cur.regs[ins.rd] = i128Val{bv: cur.outCount}
				case offI128OutSumLo:
					cur.regs[ins.rd] = i128Val{bv: cur.outSumLo}
				case offI128OutSumHi:
					cur.regs[ins.rd] = i128Val{bv: cur.outSumHi}
				default:
					return "", "", fmt.Errorf("pc=%d unsupported AMD64 int128Args load disp=%d", ins.pc, ins.disp)
				}
			} else if base.isCol {
				if ins.disp == 0 {
					cur.regs[ins.rd] = i128Val{bv: inp.xLo}
				} else if ins.disp == 8 {
					cur.regs[ins.rd] = i128Val{bv: inp.xHi}
				} else {
					return "", "", fmt.Errorf("pc=%d unexpected AMD64 Int128 col load disp=%d", ins.pc, ins.disp)
				}
			} else {
				return "", "", fmt.Errorf("pc=%d AMD64 Int128 load from untagged reg %d", ins.pc, ins.rm)
			}
		case "store":
			if !cur.regs[ins.rm].isArgs {
				return "", "", fmt.Errorf("pc=%d AMD64 Int128 store to non-args reg %d", ins.pc, ins.rm)
			}
			switch ins.disp {
			case offI128OutCount:
				cur.outCount = cur.regs[ins.rd].bv
			case offI128OutSumLo:
				cur.outSumLo = cur.regs[ins.rd].bv
			case offI128OutSumHi:
				cur.outSumHi = cur.regs[ins.rd].bv
			default:
				return "", "", fmt.Errorf("pc=%d unsupported AMD64 int128Args store disp=%d", ins.pc, ins.disp)
			}
		case "jcc":
			if i < loopHeadIdx && ins.cond == 0x4 && ins.target == len(code)-1 {
				// Skip earlyRet when rowCount == 0.
				break
			}
			cb, cerr := c.evalX64Cond(cur.flags, ins.cond)
			if cerr != nil {
				return "", "", cerr
			}
			ti, ok := offToIdx[ins.target]
			if !ok {
				return "", "", fmt.Errorf("pc=%d bad jcc target %d", ins.pc, ins.target)
			}
			if cb == "true" {
				fallSt = nil
				takenSt = cur
				takenIdx = ti
				break
			}
			if cb == "false" {
				break
			}
			takenSt = cur.clonePtr()
			takenSt.pcCond = c.bAnd(cur.pcCond, cb)
			takenIdx = ti
			fallSt.pcCond = c.bAnd(cur.pcCond, c.bNot(cb))
		default:
			return "", "", fmt.Errorf("pc=%d unsupported AMD64 Int128 op %s", ins.pc, ins.op)
		}
		if i+1 == loopHeadIdx && fallSt != nil {
			fallSt.pcCond = "true"
			fallSt.regs[6] = i128Val{bv: bvZero}
		}
		if fallSt != nil && fallIdx > i && fallIdx <= backIdx {
			pending[fallIdx] = c.mergeI128State(pending[fallIdx], fallSt)
		}
		if takenSt != nil && takenIdx > i && takenIdx <= backIdx {
			pending[takenIdx] = c.mergeI128State(pending[takenIdx], takenSt)
		}
	}
	if exitSt == nil {
		return "", "", fmt.Errorf("AMD64 Int128 loop produced no exit state")
	}
	outSum128 = c.defBVN(128, fmt.Sprintf("(concat %s %s)", exitSt.outSumHi, exitSt.outSumLo))
	return exitSt.outCount, outSum128, nil
}

func TestTVSIMDInt128(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping Int128 SMT translation validation under -short")
	}
	z3Path := findZ3SIMD(t)
	type i128Case struct {
		name string
		q    Int128Query
	}
	cases := []i128Case{
		{"eq_count", Int128Query{Op: Int128OpEq, Sink: SinkCount}},
		{"ne_count", Int128Query{Op: Int128OpNe, Sink: SinkCount}},
		{"lt_signed_count", Int128Query{Op: Int128OpLt, Sink: SinkCount}},
		{"ge_signed_count", Int128Query{Op: Int128OpGe, Sink: SinkCount}},
		{"lt_unsigned_count", Int128Query{Op: Int128OpLt, Unsigned: true, Sink: SinkCount}},
		{"between_signed_count", Int128Query{Op: Int128OpBetween, Sink: SinkCount}},
		{"between_unsigned_count", Int128Query{Op: Int128OpBetween, Unsigned: true, Sink: SinkCount}},
		{"sum_add_lt_signed", Int128Query{Op: Int128OpLt, Sink: SinkSumI64}},
	}
	validated := 0
	for _, tc := range cases {
		// ARM64
		{
			words, _, err := EmitARM64Int128(tc.q)
			if err != nil {
				t.Fatalf("[arm64/%s] EmitARM64Int128: %v", tc.name, err)
			}
			c := newSMTCtx()
			inp := newI128TVInputs(c)
			wantCnt, wantSum := liftI128Spec(c, tc.q, inp)
			gotCnt, gotSum, err := liftARM64Int128(c, words, inp)
			if err != nil {
				t.Fatalf("[arm64/%s] liftARM64Int128: %v", tc.name, err)
			}
			goal := fmt.Sprintf("(not (= %s %s))", gotCnt, wantCnt)
			if tc.q.Sink == SinkSumI64 {
				goal = fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", gotCnt, wantCnt, gotSum, wantSum)
			}
			assertUNSAT(t, z3Path, "arm64-int128/"+tc.name, c, goal)
			validated++
		}
		// AMD64
		{
			code, err := EmitAMD64Int128(tc.q)
			if err != nil {
				t.Fatalf("[amd64/%s] EmitAMD64Int128: %v", tc.name, err)
			}
			c := newSMTCtx()
			inp := newI128TVInputs(c)
			wantCnt, wantSum := liftI128Spec(c, tc.q, inp)
			gotCnt, gotSum, err := liftAMD64Int128(c, code, inp)
			if err != nil {
				t.Fatalf("[amd64/%s] liftAMD64Int128: %v", tc.name, err)
			}
			goal := fmt.Sprintf("(not (= %s %s))", gotCnt, wantCnt)
			if tc.q.Sink == SinkSumI64 {
				goal = fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", gotCnt, wantCnt, gotSum, wantSum)
			}
			assertUNSAT(t, z3Path, "amd64-int128/"+tc.name, c, goal)
			validated++
		}
	}
	t.Logf("Int128 SMT translation validation: %d/%d proofs (ARM64 + AMD64) proved UNSAT across all 2^128 inputs", validated, len(cases)*2)
}

// ============================================================================
// 4. StringView16 Inline-String Symbolic Translation Validation (ARM64 & AMD64)
// ============================================================================

type s16TVInputs struct {
	ptrArgsAddr  string
	ptrColAddr   string
	ptrArenaAddr string
	ptrTgtAddr   string
	rowCount     string
	rowLen       string
	rowPrefix    string // uint64 with upper 32 bits == 0, bytes >= rowLen zeroed
	rowTail      string // uint64 with bytes >= rowLen zeroed
	tgtLen       string
	tgtPrefix    string // uint64 with upper 32 bits == 0, bytes >= tgtLen zeroed
	tgtTail      string // uint64 with bytes >= tgtLen zeroed
	initOutCount string
}

func assertValidInlineStr(c *smtCtx, lenBV, pfxBV, tailBV string) {
	// 0 <= len <= 12
	c.assertExpr(fmt.Sprintf("(bvule %s %s)", lenBV, bvLit(12)))
	// Prefix fits in low 32 bits.
	c.assertExpr(fmt.Sprintf("(= ((_ extract 63 32) %s) #x00000000)", pfxBV))
	// Bytes >= len are zero-padded in 96-bit big-endian (pfx32 || tail64).
	s96 := fmt.Sprintf("(concat ((_ extract 31 0) %s) %s)", pfxBV, tailBV)
	// lowBits = (12 - len) * 8; mask of valid high bits = (allOnes96 << lowBits)
	padBits := fmt.Sprintf("(bvshl (bvsub (_ bv12 96) ((_ zero_extend 32) %s)) (_ bv3 96))", lenBV)
	validMask := fmt.Sprintf("(bvshl #xffffffffffffffffffffffff %s)", padBits)
	c.assertExpr(fmt.Sprintf("(= (bvand %s (bvnot %s)) (_ bv0 96))", s96, validMask))
}

func newS16TVInputs(c *smtCtx) *s16TVInputs {
	nonNull := func(name string) string {
		s := c.declBV64(name)
		c.assertExpr(fmt.Sprintf("(distinct %s %s)", s, bvZero))
		return s
	}
	inp := &s16TVInputs{
		ptrArgsAddr:  nonNull("s16_ptr_args"),
		ptrColAddr:   nonNull("s16_ptr_col"),
		ptrArenaAddr: nonNull("s16_ptr_arena"),
		ptrTgtAddr:   nonNull("s16_ptr_tgt"),
		rowCount:     c.declBV64("s16_row_count"),
		rowLen:       c.declBV64("s16_row_len"),
		rowPrefix:    c.declBV64("s16_row_pfx"),
		rowTail:      c.declBV64("s16_row_tail"),
		tgtLen:       c.declBV64("s16_tgt_len"),
		tgtPrefix:    c.declBV64("s16_tgt_pfx"),
		tgtTail:      c.declBV64("s16_tgt_tail"),
		initOutCount: c.declBV64("s16_init_cnt"),
	}
	c.assertExpr(fmt.Sprintf("(bvult %s %s)", bvZero, inp.rowCount))
	assertValidInlineStr(c, inp.rowLen, inp.rowPrefix, inp.rowTail)
	assertValidInlineStr(c, inp.tgtLen, inp.tgtPrefix, inp.tgtTail)
	return inp
}

func liftS16InlineSpec(c *smtCtx, op StrView16Op, inp *s16TVInputs) string {
	row96 := c.defBVN(96, fmt.Sprintf("(concat ((_ extract 31 0) %s) %s)", inp.rowPrefix, inp.rowTail))
	tgt96 := c.defBVN(96, fmt.Sprintf("(concat ((_ extract 31 0) %s) %s)", inp.tgtPrefix, inp.tgtTail))
	var match string
	switch op {
	case StrOpEq:
		match = c.defBool(fmt.Sprintf("(and (= %s %s) (= %s %s))", inp.rowLen, inp.tgtLen, row96, tgt96))
	case StrOpNe:
		match = c.defBool(fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", inp.rowLen, inp.tgtLen, row96, tgt96))
	case StrOpLt:
		match = c.defBool(fmt.Sprintf("(or (bvult %s %s) (and (= %s %s) (bvult %s %s)))", row96, tgt96, row96, tgt96, inp.rowLen, inp.tgtLen))
	case StrOpGe:
		match = c.defBool(fmt.Sprintf("(not (or (bvult %s %s) (and (= %s %s) (bvult %s %s))))", row96, tgt96, row96, tgt96, inp.rowLen, inp.tgtLen))
	case StrOpPrefix:
		padBits := fmt.Sprintf("(bvshl (bvsub (_ bv12 96) ((_ zero_extend 32) %s)) (_ bv3 96))", inp.tgtLen)
		pfxMask := c.defBVN(96, fmt.Sprintf("(bvshl #xffffffffffffffffffffffff %s)", padBits))
		match = c.defBool(fmt.Sprintf("(and (bvuge %s %s) (= (bvand %s %s) %s))", inp.rowLen, inp.tgtLen, row96, pfxMask, tgt96))
	default:
		panic(fmt.Sprintf("unsupported StrView16Op %d", op))
	}
	return c.iteBV(match, c.bvAdd(inp.initOutCount, bvOne), inp.initOutCount)
}

type s16Kind uint8

const (
	s16None s16Kind = iota
	s16Args
	s16Col
	s16Arena
	s16Tgt
)

type s16Val struct {
	bv   string
	kind s16Kind
}

type s16State struct {
	pcCond       string
	regs         [16]s16Val
	flags        tvFlags
	outCount     string
	oobFlag      string
	arenaTouched string
}

func (s *s16State) clonePtr() *s16State {
	cp := *s
	return &cp
}

func (c *smtCtx) mergeS16State(dst, src *s16State) *s16State {
	if dst == nil {
		return src.clonePtr()
	}
	if src == nil {
		return dst
	}
	u := src.pcCond
	out := &s16State{
		pcCond:       c.bOr(dst.pcCond, u),
		flags:        c.iteFlags(u, src.flags, dst.flags),
		outCount:     c.iteBV(u, src.outCount, dst.outCount),
		oobFlag:      c.iteBV(u, src.oobFlag, dst.oobFlag),
		arenaTouched: c.bOr(dst.arenaTouched, src.arenaTouched),
	}
	for r := range 16 {
		k := src.regs[r].kind
		if dst.regs[r].kind != k {
			k = s16None
		}
		out.regs[r] = s16Val{
			bv:   c.iteBV(u, src.regs[r].bv, dst.regs[r].bv),
			kind: k,
		}
	}
	return out
}

func liftARM64StrView16Inline(c *smtCtx, words []uint32, inp *s16TVInputs) (outCount, arenaTouched string, err error) {
	if len(words) == 0 || words[len(words)-1] != 0xD65F03C0 {
		return "", "", fmt.Errorf("ARM64 StrView16 stream missing RET")
	}
	// Outer loop back branch is the last backward B.LT preceded by ADD X1,X1,#1; CMP X1,X2.
	loopHead, backBranch, err := findARM64ScalarLoop(words)
	if err != nil {
		return "", "", err
	}

	readReg := func(st *s16State, r uint32) s16Val {
		if r == 31 {
			return s16Val{bv: bvZero}
		}
		return st.regs[r]
	}

	initSt := &s16State{
		pcCond:       "true",
		flags:        tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		outCount:     inp.initOutCount,
		oobFlag:      bvZero,
		arenaTouched: "false",
	}
	for r := range 16 {
		initSt.regs[r] = s16Val{bv: bvZero}
	}
	initSt.regs[0] = s16Val{bv: inp.ptrArgsAddr, kind: s16Args}

	arenaTouched = "false"
	pending := map[int]*s16State{0: initSt}
	var exitSt *s16State

	for pc := 0; pc <= backBranch; pc++ {
		cur, ok := pending[pc]
		if !ok || cur.pcCond == "false" {
			continue
		}
		if pc == backBranch {
			exitSt = c.mergeS16State(exitSt, cur)
			continue
		}
		w := words[pc]
		rd, rn, rm := w&31, (w>>5)&31, (w>>16)&31
		fallPC, takenPC := pc+1, -1
		var fallSt, takenSt *s16State = cur, nil

		switch {
		case (w & 0xFF800000) == 0xD2800000: // MOVZ
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			cur.regs[rd] = s16Val{bv: bvLit(imm16 << hw)}
		case (w & 0xFF800000) == 0xF2800000: // MOVK
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			nv := c.bvOr(c.bvAnd(readReg(cur, rd).bv, bvLit(^(uint64(0xFFFF)<<hw))), bvLit(imm16<<hw))
			cur.regs[rd] = s16Val{bv: nv}
		case (w & 0xFF800000) == 0x92800000: // MOVN
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			cur.regs[rd] = s16Val{bv: bvLit(^(imm16 << hw))}
		case (w & 0xFFC00000) == 0x91000000: // ADD imm12
			imm12 := uint64((w >> 10) & 0xFFF)
			a := readReg(cur, rn)
			cur.regs[rd] = s16Val{bv: c.bvAdd(a.bv, bvLit(imm12)), kind: a.kind}
		case (w & 0xFFC00000) == 0xD1000000: // SUB imm12
			imm12 := uint64((w >> 10) & 0xFFF)
			cur.regs[rd] = s16Val{bv: c.bvSub(readReg(cur, rn).bv, bvLit(imm12))}
		case (w & 0xFFC00000) == 0xF1000000: // CMP imm12
			imm12 := uint64((w >> 10) & 0xFFF)
			cur.flags = c.subFlagsARM64(readReg(cur, rn).bv, bvLit(imm12))
		case (w & 0xFFC00000) == 0xD3400000: // UBFM (LSL/LSR)
			immr, imms := decodeARM64BitmaskUBFM(w)
			a := readReg(cur, rn).bv
			if imms == 63 {
				cur.regs[rd] = s16Val{bv: c.bvLShr(a, bvLit(uint64(immr)))}
			} else {
				cur.regs[rd] = s16Val{bv: c.bvShl(a, bvLit(uint64(64-immr)))}
			}
		case (w & 0xFFE0FC00) == 0x8B000000: // ADD reg
			a, b := readReg(cur, rn), readReg(cur, rm)
			k := s16None
			if a.kind != s16None && b.kind == s16None {
				k = a.kind
			} else if b.kind != s16None && a.kind == s16None {
				k = b.kind
			}
			cur.regs[rd] = s16Val{bv: c.bvAdd(a.bv, b.bv), kind: k}
		case (w & 0xFFE0FC00) == 0xCB000000: // SUB reg
			cur.regs[rd] = s16Val{bv: c.bvSub(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE0FC00) == 0xEB000000: // CMP reg
			cur.flags = c.subFlagsARM64(readReg(cur, rn).bv, readReg(cur, rm).bv)
		case (w & 0xFFE0FC00) == 0x8A000000: // AND
			cur.regs[rd] = s16Val{bv: c.bvAnd(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE0FC00) == 0xAA000000: // ORR
			cur.regs[rd] = s16Val{bv: c.bvOr(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE0FC00) == 0x9AC02000: // LSLV
			cur.regs[rd] = s16Val{bv: c.bvShlUnmasked64(readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE00C00) == 0x9A800000: // CSEL
			cond := (w >> 12) & 15
			cb, cerr := c.evalARM64Cond(cur.flags, cond)
			if cerr != nil {
				return "", "", cerr
			}
			cur.regs[rd] = s16Val{bv: c.iteBV(cb, readReg(cur, rn).bv, readReg(cur, rm).bv)}
		case (w & 0xFFE00C00) == 0x9A800400: // CSINC/CSET
			cond := (w >> 12) & 15
			cb, cerr := c.evalARM64Cond(cur.flags, cond)
			if cerr != nil {
				return "", "", cerr
			}
			cur.regs[rd] = s16Val{bv: c.iteBV(cb, readReg(cur, rn).bv, c.bvAdd(readReg(cur, rm).bv, bvOne))}
		case (w & 0xFFC00000) == 0xF9400000: // LDR Xt, [Xn, #uimm*8]
			off := uint32(((w >> 10) & 0xFFF) << 3)
			base := readReg(cur, rn)
			if base.kind == s16Args {
				switch off {
				case offStr16RowCount:
					cur.regs[rd] = s16Val{bv: inp.rowCount}
				case offStr16ColPtr:
					cur.regs[rd] = s16Val{bv: inp.ptrColAddr, kind: s16Col}
				case offStr16ArenaPtr:
					cur.regs[rd] = s16Val{bv: inp.ptrArenaAddr, kind: s16Arena}
				case offStr16ArenaLen:
					cur.regs[rd] = s16Val{bv: bvZero}
				case offStr16HasNull:
					cur.regs[rd] = s16Val{bv: bvZero}
				case offStr16TargetPtr:
					cur.regs[rd] = s16Val{bv: inp.ptrTgtAddr, kind: s16Tgt}
				case offStr16TargetLen:
					cur.regs[rd] = s16Val{bv: inp.tgtLen}
				case offStr16TargetPrefix:
					cur.regs[rd] = s16Val{bv: inp.tgtPrefix}
				case offStr16TargetTail:
					cur.regs[rd] = s16Val{bv: inp.tgtTail}
				case offStr16OutCount:
					cur.regs[rd] = s16Val{bv: cur.outCount}
				default:
					return "", "", fmt.Errorf("pc=%d unsupported strView16Args LDR off=%d", pc, off)
				}
			} else if base.kind == s16Col && off == 8 {
				cur.regs[rd] = s16Val{bv: inp.rowTail}
			} else {
				return "", "", fmt.Errorf("pc=%d unexpected StrView16 LDR kind=%d off=%d", pc, base.kind, off)
			}
		case (w & 0xFFC00000) == 0xB9400000: // LDR Wt, [Xn, #uimm*4]
			off := uint32(((w >> 10) & 0xFFF) << 2)
			base := readReg(cur, rn)
			if base.kind != s16Col {
				return "", "", fmt.Errorf("pc=%d LDR W from non-col kind %d", pc, base.kind)
			}
			switch off {
			case 0:
				cur.regs[rd] = s16Val{bv: inp.rowLen}
			case 4:
				cur.regs[rd] = s16Val{bv: inp.rowPrefix}
			default:
				return "", "", fmt.Errorf("pc=%d unexpected StrView16 LDR W off=%d", pc, off)
			}
		case (w & 0xFFE0FC00) == 0x38606800: // LDRB Wt, [Xn, Xm] (arena or target byte load)
			base := readReg(cur, rn)
			if base.kind == s16Arena || base.kind == s16Tgt {
				arenaTouched = c.bOr(arenaTouched, cur.pcCond)
				cur.arenaTouched = c.bOr(cur.arenaTouched, cur.pcCond)
				cur.regs[rd] = s16Val{bv: bvZero}
			} else {
				return "", "", fmt.Errorf("pc=%d unexpected LDRB base kind %d", pc, base.kind)
			}
		case (w & 0xFC000000) == 0x14000000: // B #imm26
			imm := int32(w<<6) >> 6
			fallPC = -1
			fallSt = nil
			takenPC = pc + int(imm)
			takenSt = cur
		case (w & 0xFF000010) == 0x54000000: // B.cond #imm19
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			cond := w & 15
			cb, cerr := c.evalARM64Cond(cur.flags, cond)
			if cerr != nil {
				return "", "", cerr
			}
			takenSt = cur.clonePtr()
			takenSt.pcCond = c.bAnd(cur.pcCond, cb)
			takenPC = target
			fallSt.pcCond = c.bAnd(cur.pcCond, c.bNot(cb))
			if target <= pc {
				// Inner arena loop backward edge must be unreachable for inline strings!
				arenaTouched = c.bOr(arenaTouched, takenSt.pcCond)
				takenSt = nil
			}
		case (w & 0xFF000000) == 0xB4000000: // CBZ
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if pc < loopHead && rd == 2 {
				break // skip earlyRet when rowCount > 0
			}
			rv := readReg(cur, rd).bv
			if rv == bvZero {
				fallSt = nil
				takenSt = cur
				takenPC = target
				break
			}
			cb := c.defBool(fmt.Sprintf("(= %s %s)", rv, bvZero))
			takenSt = cur.clonePtr()
			takenSt.pcCond = c.bAnd(cur.pcCond, cb)
			takenPC = target
			fallSt.pcCond = c.bAnd(cur.pcCond, c.bNot(cb))
		case (w & 0xFF000000) == 0xB5000000: // CBNZ
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			cb := c.bvNZ(readReg(cur, rd).bv)
			takenSt = cur.clonePtr()
			takenSt.pcCond = c.bAnd(cur.pcCond, cb)
			takenPC = target
			fallSt.pcCond = c.bAnd(cur.pcCond, c.bNot(cb))
		default:
			return "", "", fmt.Errorf("pc=%d unsupported ARM64 StrView16 opcode %#08x", pc, w)
		}
		if pc+1 == loopHead && fallSt != nil {
			fallSt.pcCond = "true"
			fallSt.regs[1] = s16Val{bv: bvZero}
		}
		if fallSt != nil && fallPC > pc && fallPC <= backBranch {
			pending[fallPC] = c.mergeS16State(pending[fallPC], fallSt)
		}
		if takenSt != nil && takenPC > pc && takenPC <= backBranch {
			pending[takenPC] = c.mergeS16State(pending[takenPC], takenSt)
		} else if takenSt != nil && takenPC > backBranch {
			// Branch to OOB handler must be unreachable for inline strings!
			arenaTouched = c.bOr(arenaTouched, takenSt.pcCond)
		}
	}
	if exitSt == nil {
		return "", "", fmt.Errorf("ARM64 StrView16 loop produced no exit state")
	}
	// After the loop, EmitARM64StrView16 holds updated OutCount in X13 (and stores it after B toStore).
	return exitSt.regs[13].bv, c.bOr(arenaTouched, exitSt.arenaTouched), nil
}

func liftAMD64StrView16Inline(c *smtCtx, code []byte, inp *s16TVInputs) (outCount, arenaTouched string, err error) {
	insts, offToIdx, err := decodeX64ExtStream(code)
	if err != nil {
		return "", "", err
	}
	// Outer loop back branch: ADD RSI, 1; CMP RSI, R8; JB outerHead (cond 0x2).
	loopHeadIdx, backIdx := -1, -1
	for i := len(insts) - 1; i >= 2; i-- {
		ins := insts[i]
		if ins.op == "jcc" && ins.cond == 0x2 && ins.target < ins.pc &&
			insts[i-2].op == "add_imm8" && insts[i-2].rd == 6 && insts[i-2].imm == 1 &&
			insts[i-1].op == "cmp" && insts[i-1].rd == 6 && insts[i-1].rm == 8 {
			ti, ok := offToIdx[ins.target]
			if !ok {
				return "", "", fmt.Errorf("AMD64 StrView16 back branch target invalid")
			}
			loopHeadIdx, backIdx = ti, i
			break
		}
	}
	if loopHeadIdx < 0 {
		return "", "", fmt.Errorf("AMD64 StrView16 outer loop not found")
	}

	initSt := &s16State{
		pcCond:       "true",
		flags:        tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		outCount:     inp.initOutCount,
		oobFlag:      bvZero,
		arenaTouched: "false",
	}
	for r := range 16 {
		initSt.regs[r] = s16Val{bv: bvZero}
	}
	initSt.regs[7] = s16Val{bv: inp.ptrArgsAddr, kind: s16Args}

	arenaTouched = "false"
	pending := map[int]*s16State{0: initSt}
	var exitSt *s16State

	for i := 0; i <= backIdx; i++ {
		cur, ok := pending[i]
		if !ok || cur.pcCond == "false" {
			continue
		}
		if i == backIdx {
			exitSt = c.mergeS16State(exitSt, cur)
			continue
		}
		ins := insts[i]
		fallIdx, takenIdx := i+1, -1
		var fallSt, takenSt *s16State = cur, nil

		switch ins.op {
		case "mov_imm":
			cur.regs[ins.rd] = s16Val{bv: bvLit(ins.imm)}
		case "mov_rr":
			cur.regs[ins.rd] = cur.regs[ins.rm]
		case "add":
			a, b := cur.regs[ins.rd], cur.regs[ins.rm]
			k := s16None
			if a.kind != s16None && b.kind == s16None {
				k = a.kind
			} else if b.kind != s16None && a.kind == s16None {
				k = b.kind
			}
			cur.flags = c.addFlagsX64(a.bv, b.bv)
			cur.regs[ins.rd] = s16Val{bv: c.bvAdd(a.bv, b.bv), kind: k}
		case "sub":
			a, b := cur.regs[ins.rd].bv, cur.regs[ins.rm].bv
			cur.flags = c.subFlagsX64(a, b)
			cur.regs[ins.rd] = s16Val{bv: c.bvSub(a, b)}
		case "and":
			r := c.bvAnd(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
			cur.flags = c.logicFlagsX64(r)
			cur.regs[ins.rd] = s16Val{bv: r}
		case "xor":
			r := c.bvXor(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
			cur.flags = c.logicFlagsX64(r)
			cur.regs[ins.rd] = s16Val{bv: r}
		case "cmp":
			cur.flags = c.subFlagsX64(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
		case "cmp_imm8":
			cur.flags = c.subFlagsX64(cur.regs[ins.rd].bv, bvLit(ins.imm))
		case "sub_imm8":
			a := cur.regs[ins.rd].bv
			cur.flags = c.subFlagsX64(a, bvLit(ins.imm))
			cur.regs[ins.rd] = s16Val{bv: c.bvSub(a, bvLit(ins.imm))}
		case "add_imm8":
			a := cur.regs[ins.rd].bv
			cur.flags = c.addFlagsX64(a, bvLit(ins.imm))
			cur.regs[ins.rd] = s16Val{bv: c.bvAdd(a, bvLit(ins.imm))}
		case "test":
			r := c.bvAnd(cur.regs[ins.rd].bv, cur.regs[ins.rm].bv)
			if r == bvZero {
				cur.flags = tvFlags{z: "true", n: "false", cf: "false", v: "false"}
			} else {
				cur.flags = c.logicFlagsX64(r)
			}
		case "shl_imm":
			cur.regs[ins.rd] = s16Val{bv: c.bvShl(cur.regs[ins.rd].bv, bvLit(ins.imm))}
		case "shl_cl":
			cur.regs[ins.rd] = s16Val{bv: c.bvShlUnmasked64(cur.regs[ins.rd].bv, cur.regs[1].bv)}
		case "cmov":
			cb, cerr := c.evalX64Cond(cur.flags, ins.cond)
			if cerr != nil {
				return "", "", cerr
			}
			cur.regs[ins.rd] = s16Val{bv: c.iteBV(cb, cur.regs[ins.rm].bv, cur.regs[ins.rd].bv)}
		case "setcc":
			cb, cerr := c.evalX64Cond(cur.flags, ins.cond)
			if cerr != nil {
				return "", "", cerr
			}
			lowCleared := c.bvAnd(cur.regs[ins.rd].bv, bvLit(^uint64(0xFF)))
			cur.regs[ins.rd] = s16Val{bv: c.bvOr(lowCleared, c.boolBV(cb))}
		case "movzx8":
			cur.regs[ins.rd] = s16Val{bv: c.bvAnd(cur.regs[ins.rm].bv, bvLit(0xFF))}
		case "load_q":
			base := cur.regs[ins.rm]
			if base.kind == s16Args {
				switch ins.disp {
				case offStr16RowCount:
					cur.regs[ins.rd] = s16Val{bv: inp.rowCount}
				case offStr16ColPtr:
					cur.regs[ins.rd] = s16Val{bv: inp.ptrColAddr, kind: s16Col}
				case offStr16ArenaPtr:
					cur.regs[ins.rd] = s16Val{bv: inp.ptrArenaAddr, kind: s16Arena}
				case offStr16ArenaLen:
					cur.regs[ins.rd] = s16Val{bv: bvZero}
				case offStr16HasNull:
					cur.regs[ins.rd] = s16Val{bv: bvZero}
				case offStr16TargetPtr:
					cur.regs[ins.rd] = s16Val{bv: inp.ptrTgtAddr, kind: s16Tgt}
				case offStr16TargetLen:
					cur.regs[ins.rd] = s16Val{bv: inp.tgtLen}
				case offStr16TargetPrefix:
					cur.regs[ins.rd] = s16Val{bv: inp.tgtPrefix}
				case offStr16TargetTail:
					cur.regs[ins.rd] = s16Val{bv: inp.tgtTail}
				case offStr16OutCount:
					cur.regs[ins.rd] = s16Val{bv: cur.outCount}
				default:
					return "", "", fmt.Errorf("pc=%d unsupported AMD64 strView16Args load disp=%d", ins.pc, ins.disp)
				}
			} else if base.kind == s16Col && ins.disp == 8 {
				cur.regs[ins.rd] = s16Val{bv: inp.rowTail}
			} else {
				return "", "", fmt.Errorf("pc=%d unexpected AMD64 StrView16 load_q kind=%d disp=%d", ins.pc, base.kind, ins.disp)
			}
		case "load_w":
			base := cur.regs[ins.rm]
			if base.kind != s16Col {
				return "", "", fmt.Errorf("pc=%d AMD64 load_w from non-col kind %d", ins.pc, base.kind)
			}
			switch ins.disp {
			case 0:
				cur.regs[ins.rd] = s16Val{bv: inp.rowLen}
			case 4:
				cur.regs[ins.rd] = s16Val{bv: inp.rowPrefix}
			default:
				return "", "", fmt.Errorf("pc=%d unexpected AMD64 StrView16 load_w disp=%d", ins.pc, ins.disp)
			}
		case "load_zx_byte_sib":
			base := cur.regs[ins.rm]
			if base.kind == s16Arena || base.kind == s16Tgt {
				arenaTouched = c.bOr(arenaTouched, cur.pcCond)
				cur.arenaTouched = c.bOr(cur.arenaTouched, cur.pcCond)
				cur.regs[ins.rd] = s16Val{bv: bvZero}
			} else {
				return "", "", fmt.Errorf("pc=%d unexpected load_zx_byte_sib base kind %d", ins.pc, base.kind)
			}
		case "store":
			if cur.regs[ins.rm].kind != s16Args || ins.disp != offStr16OutCount {
				return "", "", fmt.Errorf("pc=%d unexpected AMD64 StrView16 store", ins.pc)
			}
			cur.outCount = cur.regs[ins.rd].bv
		case "jmp":
			ti, ok := offToIdx[ins.target]
			if !ok {
				return "", "", fmt.Errorf("pc=%d bad jmp target %d", ins.pc, ins.target)
			}
			fallIdx = -1
			fallSt = nil
			takenIdx = ti
			takenSt = cur
		case "jcc":
			if i < loopHeadIdx && ins.cond == 0x4 && ins.target == len(code)-1 {
				break // skip earlyRet when rowCount > 0
			}
			cb, cerr := c.evalX64Cond(cur.flags, ins.cond)
			if cerr != nil {
				return "", "", cerr
			}
			ti, ok := offToIdx[ins.target]
			if !ok {
				return "", "", fmt.Errorf("pc=%d bad jcc target %d", ins.pc, ins.target)
			}
			if cb == "true" {
				fallSt = nil
				takenSt = cur
				takenIdx = ti
				break
			}
			if cb == "false" {
				break
			}
			takenSt = cur.clonePtr()
			takenSt.pcCond = c.bAnd(cur.pcCond, cb)
			takenIdx = ti
			fallSt.pcCond = c.bAnd(cur.pcCond, c.bNot(cb))
			if ti <= i {
				// Inner arena loop backward edge must be unreachable for inline strings!
				arenaTouched = c.bOr(arenaTouched, takenSt.pcCond)
				takenSt = nil
			}
		default:
			return "", "", fmt.Errorf("pc=%d unsupported AMD64 StrView16 op %s", ins.pc, ins.op)
		}
		if i+1 == loopHeadIdx && fallSt != nil {
			fallSt.pcCond = "true"
			fallSt.regs[6] = s16Val{bv: bvZero}
		}
		if fallSt != nil && fallIdx > i && fallIdx <= backIdx {
			pending[fallIdx] = c.mergeS16State(pending[fallIdx], fallSt)
		}
		if takenSt != nil && takenIdx > i && takenIdx <= backIdx {
			pending[takenIdx] = c.mergeS16State(pending[takenIdx], takenSt)
		} else if takenSt != nil && takenIdx > backIdx {
			// Branch to OOB handler must be unreachable for inline strings!
			arenaTouched = c.bOr(arenaTouched, takenSt.pcCond)
		}
	}
	if exitSt == nil {
		return "", "", fmt.Errorf("AMD64 StrView16 loop produced no exit state")
	}
	return exitSt.outCount, c.bOr(arenaTouched, exitSt.arenaTouched), nil
}

func TestTVSIMDStrView16Inline(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping StringView16 inline SMT translation validation under -short")
	}
	z3Path := findZ3SIMD(t)
	ops := []struct {
		name string
		op   StrView16Op
	}{
		{"eq_count", StrOpEq},
		{"ne_count", StrOpNe},
		{"lt_count", StrOpLt},
		{"ge_count", StrOpGe},
		{"prefix_count", StrOpPrefix},
	}
	validated := 0
	for _, tc := range ops {
		q := StrView16Query{Op: tc.op, Sink: SinkCount}
		// ARM64
		{
			words, _, err := EmitARM64StrView16(q)
			if err != nil {
				t.Fatalf("[arm64/%s] EmitARM64StrView16: %v", tc.name, err)
			}
			c := newSMTCtx()
			inp := newS16TVInputs(c)
			wantCnt := liftS16InlineSpec(c, tc.op, inp)
			gotCnt, arenaTouched, err := liftARM64StrView16Inline(c, words, inp)
			if err != nil {
				t.Fatalf("[arm64/%s] liftARM64StrView16Inline: %v", tc.name, err)
			}
			goal := fmt.Sprintf("(not (and (not %s) (= %s %s)))", arenaTouched, gotCnt, wantCnt)
			assertUNSAT(t, z3Path, "arm64-strview16/"+tc.name, c, goal)
			validated++
		}
		// AMD64
		{
			code, err := EmitAMD64StrView16(q)
			if err != nil {
				t.Fatalf("[amd64/%s] EmitAMD64StrView16: %v", tc.name, err)
			}
			c := newSMTCtx()
			inp := newS16TVInputs(c)
			wantCnt := liftS16InlineSpec(c, tc.op, inp)
			gotCnt, arenaTouched, err := liftAMD64StrView16Inline(c, code, inp)
			if err != nil {
				t.Fatalf("[amd64/%s] liftAMD64StrView16Inline: %v", tc.name, err)
			}
			goal := fmt.Sprintf("(not (and (not %s) (= %s %s)))", arenaTouched, gotCnt, wantCnt)
			assertUNSAT(t, z3Path, "amd64-strview16/"+tc.name, c, goal)
			validated++
		}
	}
	t.Logf("StringView16 inline SMT translation validation: %d/%d proofs (ARM64 + AMD64) proved UNSAT + zero arena access across all len<=12 strings", validated, len(ops)*2)
}
