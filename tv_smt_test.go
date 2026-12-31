package exprjit

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"
)

// tv_smt_test.go implements independent Phase 2 symbolic translation validation
// using pure standard SMT-LIB 2.6 (QF_BV) discharged by Z3.
//
// Neither the ARM64 nor the AMD64 symbolic lifter shares any encoding or
// decoding logic with the emitters or verifiers.

func findZ3(t *testing.T) string {
	t.Helper()
	p, err := exec.LookPath("z3")
	if err != nil {
		if os.Getenv("REQUIRE_Z3") == "1" {
			t.Fatalf("REQUIRE_Z3=1 but z3 not found in PATH: %v", err)
		}
		t.Skipf("z3 not found in PATH; skipping SMT translation validation (set REQUIRE_Z3=1 to fail)")
	}
	return p
}

func runZ3(t *testing.T, z3Path, script string) string {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, z3Path, "-in", "-smt2")
	cmd.Stdin = strings.NewReader(script)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	out := strings.TrimSpace(stdout.String())
	if err != nil {
		t.Fatalf("z3 failed: %v\nstderr: %s\nstdout: %s\nscript:\n%s", err, stderr.String(), out, script)
	}
	return out
}

// --- Pure SMT-LIB 2.6 (QF_BV) SSA builder ---

type smtCtx struct {
	buf      strings.Builder
	next     int
	mulHiMap map[string]string
	magicDiv map[int64]MagicDiv64
}

func newSMTCtx() *smtCtx {
	c := &smtCtx{
		mulHiMap: make(map[string]string),
		magicDiv: make(map[int64]MagicDiv64),
	}
	c.buf.WriteString("(set-logic QF_BV)\n")
	return c
}

func (c *smtCtx) fresh(prefix string) string {
	name := fmt.Sprintf("%s_%d", prefix, c.next)
	c.next++
	return name
}

func (c *smtCtx) declBV64(name string) string {
	fmt.Fprintf(&c.buf, "(declare-const %s (_ BitVec 64))\n", name)
	return name
}

func (c *smtCtx) declBool(name string) string {
	fmt.Fprintf(&c.buf, "(declare-const %s Bool)\n", name)
	return name
}

func (c *smtCtx) defBV64(expr string) string {
	name := c.fresh("v")
	fmt.Fprintf(&c.buf, "(declare-const %s (_ BitVec 64))\n(assert (= %s %s))\n", name, name, expr)
	return name
}

func (c *smtCtx) defBool(expr string) string {
	name := c.fresh("b")
	fmt.Fprintf(&c.buf, "(declare-const %s Bool)\n(assert (= %s %s))\n", name, name, expr)
	return name
}

func (c *smtCtx) assertExpr(expr string) {
	fmt.Fprintf(&c.buf, "(assert %s)\n", expr)
}

func bvLit(v uint64) string {
	return fmt.Sprintf("#x%016x", v)
}

const (
	bvZero   = "#x0000000000000000"
	bvOne    = "#x0000000000000001"
	bvMask63 = "#x000000000000003f"
)

func parseBVLit(s string) (uint64, bool) {
	if len(s) == 18 && strings.HasPrefix(s, "#x") {
		v, err := strconv.ParseUint(s[2:], 16, 64)
		return v, err == nil
	}
	return 0, false
}

func (c *smtCtx) bvAdd(a, b string) string {
	if va, okA := parseBVLit(a); okA {
		if vb, okB := parseBVLit(b); okB {
			return bvLit(va + vb)
		}
	}
	return c.defBV64(fmt.Sprintf("(bvadd %s %s)", a, b))
}
func (c *smtCtx) bvSub(a, b string) string {
	if va, okA := parseBVLit(a); okA {
		if vb, okB := parseBVLit(b); okB {
			return bvLit(va - vb)
		}
	}
	return c.defBV64(fmt.Sprintf("(bvsub %s %s)", a, b))
}
func (c *smtCtx) bvMul(a, b string) string {
	if va, okA := parseBVLit(a); okA {
		if vb, okB := parseBVLit(b); okB {
			return bvLit(va * vb)
		}
	}
	return c.defBV64(fmt.Sprintf("(bvmul %s %s)", a, b))
}
func (c *smtCtx) bvNeg(a string) string {
	if va, okA := parseBVLit(a); okA {
		return bvLit(^va + 1)
	}
	return c.defBV64(fmt.Sprintf("(bvneg %s)", a))
}
func (c *smtCtx) bvAnd(a, b string) string {
	if va, okA := parseBVLit(a); okA {
		if vb, okB := parseBVLit(b); okB {
			return bvLit(va & vb)
		}
	}
	return c.defBV64(fmt.Sprintf("(bvand %s %s)", a, b))
}
func (c *smtCtx) bvOr(a, b string) string {
	if va, okA := parseBVLit(a); okA {
		if vb, okB := parseBVLit(b); okB {
			return bvLit(va | vb)
		}
	}
	return c.defBV64(fmt.Sprintf("(bvor %s %s)", a, b))
}
func (c *smtCtx) bvXor(a, b string) string {
	if va, okA := parseBVLit(a); okA {
		if vb, okB := parseBVLit(b); okB {
			return bvLit(va ^ vb)
		}
	}
	return c.defBV64(fmt.Sprintf("(bvxor %s %s)", a, b))
}
func (c *smtCtx) bvNot(a string) string {
	if va, okA := parseBVLit(a); okA {
		return bvLit(^va)
	}
	return c.defBV64(fmt.Sprintf("(bvnot %s)", a))
}
func (c *smtCtx) bvShl(a, b string) string {
	if vb, okB := parseBVLit(b); okB {
		sh := vb & 63
		if sh == 0 {
			return a
		}
		if va, okA := parseBVLit(a); okA {
			return bvLit(va << sh)
		}
		return c.defBV64(fmt.Sprintf("(bvshl %s %s)", a, bvLit(sh)))
	}
	return c.defBV64(fmt.Sprintf("(bvshl %s (bvand %s %s))", a, b, bvMask63))
}
func (c *smtCtx) bvLShr(a, b string) string {
	if vb, okB := parseBVLit(b); okB {
		sh := vb & 63
		if sh == 0 {
			return a
		}
		if va, okA := parseBVLit(a); okA {
			return bvLit(va >> sh)
		}
		return c.defBV64(fmt.Sprintf("(bvlshr %s %s)", a, bvLit(sh)))
	}
	return c.defBV64(fmt.Sprintf("(bvlshr %s (bvand %s %s))", a, b, bvMask63))
}
func (c *smtCtx) bvAShr(a, b string) string {
	if vb, okB := parseBVLit(b); okB {
		sh := vb & 63
		if sh == 0 {
			return a
		}
		if va, okA := parseBVLit(a); okA {
			return bvLit(uint64(int64(va) >> sh))
		}
		return c.defBV64(fmt.Sprintf("(bvashr %s %s)", a, bvLit(sh)))
	}
	return c.defBV64(fmt.Sprintf("(bvashr %s (bvand %s %s))", a, b, bvMask63))
}
func (c *smtCtx) bvMulHiSigned(a, b string) string {
	// Keyed by (a, b) so the QF_BV translation validation matches the exact
	// SMULH/IMUL1 hardware instruction; arithmetic correctness of the magic
	// multiplier is proved separately in exact unbounded QF_LIA by proveMagicDivLIA.
	key := a + ":" + b
	if sym, ok := c.mulHiMap[key]; ok {
		return sym
	}
	if sym, ok := c.mulHiMap[b+":"+a]; ok {
		return sym
	}
	sym := c.declBV64(c.fresh("mulhi"))
	c.mulHiMap[key] = sym
	return sym
}
func smtInt(v int64) string {
	if v >= 0 {
		return strconv.FormatInt(v, 10)
	}
	return "(- " + strconv.FormatUint(uint64(-v), 10) + ")"
}
func proveMagicDivLIA(t *testing.T, z3Path string, md MagicDiv64) {
	t.Helper()
	var b strings.Builder
	b.WriteString("(set-logic QF_LIA)\n")
	b.WriteString("(declare-const x Int)\n")
	b.WriteString("(assert (<= (- 9223372036854775808) x))\n")
	b.WriteString("(assert (<= x 9223372036854775807))\n")
	// p = x * m (exact unbounded integer product)
	b.WriteString("(declare-const p Int)\n")
	fmt.Fprintf(&b, "(assert (= p (* x %s)))\n", smtInt(md.Magic))
	// hi = floor(p / 2^64) (exact SMULH signed upper 64 bits)
	b.WriteString("(declare-const hi Int)\n")
	b.WriteString("(declare-const lo Int)\n")
	b.WriteString("(assert (= p (+ (* 18446744073709551616 hi) lo)))\n")
	b.WriteString("(assert (<= 0 lo))\n")
	b.WriteString("(assert (< lo 18446744073709551616))\n")
	// Optional addSub (+x), checked for 64-bit signed overflow.
	hiExpr := "hi"
	if md.AddSub == 1 {
		b.WriteString("(declare-const hi_add Int)\n")
		b.WriteString("(assert (= hi_add (+ hi x)))\n")
		b.WriteString("(assert (<= (- 9223372036854775808) hi_add))\n")
		b.WriteString("(assert (<= hi_add 9223372036854775807))\n")
		hiExpr = "hi_add"
	}
	// Exact arithmetic right shift: hi_expr = 2^shift * s + rem_s, 0 <= rem_s < 2^shift.
	sExpr := hiExpr
	if md.Shift > 0 {
		pow := uint64(1) << md.Shift
		b.WriteString("(declare-const s Int)\n")
		b.WriteString("(declare-const rem_s Int)\n")
		fmt.Fprintf(&b, "(assert (= %s (+ (* %d s) rem_s)))\n", hiExpr, pow)
		b.WriteString("(assert (<= 0 rem_s))\n")
		fmt.Fprintf(&b, "(assert (< rem_s %d))\n", pow)
		b.WriteString("(assert (<= (- 9223372036854775808) s))\n")
		b.WriteString("(assert (<= s 9223372036854775807))\n")
		sExpr = "s"
	}
	// Round negative quotients toward zero: q0 = s + (uint64(s) >> 63).
	b.WriteString("(declare-const q0 Int)\n")
	fmt.Fprintf(&b, "(assert (= q0 (ite (< %s 0) (+ %s 1) %s)))\n", sExpr, sExpr, sExpr)
	b.WriteString("(assert (<= (- 9223372036854775808) q0))\n")
	b.WriteString("(assert (<= q0 9223372036854775807))\n")
	qExpr := "q0"
	if md.Negate {
		b.WriteString("(declare-const q Int)\n")
		b.WriteString("(assert (= q (- q0)))\n")
		b.WriteString("(assert (<= (- 9223372036854775808) q))\n")
		b.WriteString("(assert (<= q 9223372036854775807))\n")
		qExpr = "q"
	}
	// Unique Euclidean truncated-division characterization in Z (no overflow possible).
	ad := uint64(md.Divisor)
	if md.Divisor < 0 {
		ad = uint64(-md.Divisor)
	}
	b.WriteString("(declare-const r Int)\n")
	fmt.Fprintf(&b, "(assert (= r (- x (* %s %s))))\n", qExpr, smtInt(md.Divisor))
	b.WriteString("(assert (<= (- 9223372036854775808) r))\n")
	b.WriteString("(assert (<= r 9223372036854775807))\n")
	fmt.Fprintf(&b, "(assert (not (ite (>= x 0) (and (<= 0 r) (< r %d)) (and (<= r 0) (> r (- %d))))))\n", ad, ad)
	b.WriteString("(check-sat)\n")
	out := runZ3(t, z3Path, b.String())
	if out != "unsat" {
		t.Fatalf("QF_LIA magicdiv proof FAILED for d=%d: z3 returned %q (want unsat)", md.Divisor, out)
	}
}
func (c *smtCtx) bvMagicDiv(x string, d int64) string {
	switch d {
	case 1:
		return x
	case -1:
		return c.bvNeg(x)
	case math.MinInt64:
		return c.boolBV(c.bEq(x, bvLit(uint64(d))))
	}
	md := ComputeMagicDiv64(d)
	c.magicDiv[d] = md
	q := c.bvMulHiSigned(x, bvLit(uint64(md.Magic)))
	if md.AddSub == 1 {
		q = c.bvAdd(q, x)
	}
	if md.Shift > 0 {
		q = c.bvAShr(q, bvLit(uint64(md.Shift)))
	}
	q = c.bvAdd(q, c.bvLShr(q, bvLit(63)))
	if md.Negate {
		q = c.bvNeg(q)
	}
	return q
}

func (c *smtCtx) bAnd(a, b string) string {
	if a == "true" {
		return b
	}
	if b == "true" {
		return a
	}
	if a == "false" || b == "false" {
		return "false"
	}
	if a == b {
		return a
	}
	return c.defBool(fmt.Sprintf("(and %s %s)", a, b))
}
func (c *smtCtx) bOr(a, b string) string {
	if a == "false" {
		return b
	}
	if b == "false" {
		return a
	}
	if a == "true" || b == "true" {
		return "true"
	}
	if a == b {
		return a
	}
	return c.defBool(fmt.Sprintf("(or %s %s)", a, b))
}
func (c *smtCtx) bNot(a string) string {
	if a == "true" {
		return "false"
	}
	if a == "false" {
		return "true"
	}
	return c.defBool(fmt.Sprintf("(not %s)", a))
}
func (c *smtCtx) bEq(a, b string) string { return c.defBool(fmt.Sprintf("(= %s %s)", a, b)) }
func (c *smtCtx) bNe(a, b string) string { return c.defBool(fmt.Sprintf("(distinct %s %s)", a, b)) }

func (c *smtCtx) iteBV(cond, t, f string) string {
	if cond == "true" || t == f {
		return t
	}
	if cond == "false" {
		return f
	}
	return c.defBV64(fmt.Sprintf("(ite %s %s %s)", cond, t, f))
}
func (c *smtCtx) iteBool(cond, t, f string) string {
	if cond == "true" || t == f {
		return t
	}
	if cond == "false" {
		return f
	}
	return c.defBool(fmt.Sprintf("(ite %s %s %s)", cond, t, f))
}
func (c *smtCtx) bvNZ(a string) string { return c.defBool(fmt.Sprintf("(distinct %s %s)", a, bvZero)) }
func (c *smtCtx) boolBV(b string) string {
	if b == "true" {
		return bvOne
	}
	if b == "false" {
		return bvZero
	}
	return c.defBV64(fmt.Sprintf("(ite %s %s %s)", b, bvOne, bvZero))
}

func (c *smtCtx) msb(a string) string {
	return fmt.Sprintf("((_ extract 63 63) %s)", a)
}

// --- Architectural NZCV flags ---

type tvFlags struct {
	z, n, cf, v string // Bool expressions; ARM64 cf = no-borrow (a>=u b), x64 cf = borrow (a<u b)
}

func (c *smtCtx) subFlagsARM64(a, b string) tvFlags {
	r := c.bvSub(a, b)
	return tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(bvuge %s %s)", a, b)),
		v:  c.defBool(fmt.Sprintf("(and (distinct %s %s) (distinct %s %s))", c.msb(a), c.msb(b), c.msb(r), c.msb(a))),
	}
}

func (c *smtCtx) subFlagsX64(a, b string) tvFlags {
	r := c.bvSub(a, b)
	return tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(bvult %s %s)", a, b)),
		v:  c.defBool(fmt.Sprintf("(and (distinct %s %s) (distinct %s %s))", c.msb(a), c.msb(b), c.msb(r), c.msb(a))),
	}
}

func (c *smtCtx) addFlagsX64(a, b string) tvFlags {
	r := c.bvAdd(a, b)
	return tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: c.defBool(fmt.Sprintf("(bvult %s %s)", r, a)),
		v:  c.defBool(fmt.Sprintf("(and (= %s %s) (distinct %s %s))", c.msb(a), c.msb(b), c.msb(r), c.msb(a))),
	}
}

func (c *smtCtx) logicFlagsX64(r string) tvFlags {
	return tvFlags{
		z:  c.defBool(fmt.Sprintf("(= %s %s)", r, bvZero)),
		n:  c.defBool(fmt.Sprintf("(= %s #b1)", c.msb(r))),
		cf: "false",
		v:  "false",
	}
}

func (c *smtCtx) iteFlags(cond string, t, f tvFlags) tvFlags {
	return tvFlags{
		z:  c.iteBool(cond, t.z, f.z),
		n:  c.iteBool(cond, t.n, f.n),
		cf: c.iteBool(cond, t.cf, f.cf),
		v:  c.iteBool(cond, t.v, f.v),
	}
}

func (c *smtCtx) evalARM64Cond(fl tvFlags, cond uint32) (string, error) {
	switch cond {
	case 0: // EQ
		return fl.z, nil
	case 1: // NE
		return c.bNot(fl.z), nil
	case 2: // HS/CS
		return fl.cf, nil
	case 3: // CC/LO
		return c.bNot(fl.cf), nil
	case 4: // MI
		return fl.n, nil
	case 5: // PL
		return c.bNot(fl.n), nil
	case 8: // HI
		return c.bAnd(fl.cf, c.bNot(fl.z)), nil
	case 9: // LS
		return c.bOr(c.bNot(fl.cf), fl.z), nil
	case 10: // GE
		return c.bEq(fl.n, fl.v), nil
	case 11: // LT
		return c.bNe(fl.n, fl.v), nil
	case 12: // GT
		return c.bAnd(c.bNot(fl.z), c.bEq(fl.n, fl.v)), nil
	case 13: // LE
		return c.bOr(fl.z, c.bNe(fl.n, fl.v)), nil
	case 14: // AL
		return "true", nil
	default:
		return "", fmt.Errorf("unsupported ARM64 cond %d", cond)
	}
}

func (c *smtCtx) evalX64Cond(fl tvFlags, cond uint8) (string, error) {
	switch cond {
	case 0x2: // B/C
		return fl.cf, nil
	case 0x3: // AE/NC
		return c.bNot(fl.cf), nil
	case 0x4: // E/Z
		return fl.z, nil
	case 0x5: // NE/NZ
		return c.bNot(fl.z), nil
	case 0x6: // BE
		return c.bOr(fl.cf, fl.z), nil
	case 0x7: // A
		return c.bAnd(c.bNot(fl.cf), c.bNot(fl.z)), nil
	case 0xC: // L
		return c.bNe(fl.n, fl.v), nil
	case 0xD: // GE
		return c.bEq(fl.n, fl.v), nil
	case 0xE: // LE
		return c.bOr(fl.z, c.bNe(fl.n, fl.v)), nil
	case 0xF: // G
		return c.bAnd(c.bNot(fl.z), c.bEq(fl.n, fl.v)), nil
	default:
		return "", fmt.Errorf("unsupported x64 cond %#x", cond)
	}
}

// --- Symbolic pointer tags & machine state ---

type ptrKind uint8

const (
	ptrNone ptrKind = iota
	ptrArgs
	ptrCol
	ptrColNull
	ptrSpill
	ptrOutI64
	ptrOutNulls
	ptrConflict
)

type tvVal struct {
	bv     string
	kind   ptrKind
	ptrIdx int
}

func bvVal(s string) tvVal { return tvVal{bv: s} }

type tvInputs struct {
	cols            [MaxCols]string
	colNullBits     [MaxCols]string // Bool
	colNullWords    [MaxCols]string // BV64 with bit (row&63) == colNullBits[c]
	ptrArgsAddr     string
	ptrSpillAddr    string
	ptrOutI64Addr   string
	ptrOutNullsAddr string
	ptrColAddr      [MaxCols]string
	ptrColNullAddr  [MaxCols]string
	row             string
	rowCount        string
	initOutCount    string
	initOutSum      string
	initNullsWord   string // BV64 with bit (row&63) == 0
}

type tvMem struct {
	spill        map[int]string
	outCount     string
	outSum       string
	outI64       string
	outNullsWord string
}

func (m tvMem) clone() tvMem {
	sp := make(map[int]string, len(m.spill))
	for k, v := range m.spill {
		sp[k] = v
	}
	return tvMem{
		spill:        sp,
		outCount:     m.outCount,
		outSum:       m.outSum,
		outI64:       m.outI64,
		outNullsWord: m.outNullsWord,
	}
}

type tvState struct {
	pcCond string
	regs   [16]tvVal
	flags  tvFlags
	mem    tvMem
}

func (s tvState) clone() tvState {
	return tvState{
		pcCond: s.pcCond,
		regs:   s.regs,
		flags:  s.flags,
		mem:    s.mem.clone(),
	}
}

func (c *smtCtx) mergeVal(cond string, a, b tvVal) (tvVal, error) {
	if a.kind != b.kind || a.ptrIdx != b.ptrIdx {
		return tvVal{kind: ptrConflict, bv: c.iteBV(cond, a.bv, b.bv)}, nil
	}
	return tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: c.iteBV(cond, a.bv, b.bv)}, nil
}

func (c *smtCtx) mergeState(dst, src *tvState) (*tvState, error) {
	if dst == nil {
		cp := src.clone()
		return &cp, nil
	}
	if src == nil {
		return dst, nil
	}
	useSrc := src.pcCond
	newCond := c.bOr(dst.pcCond, useSrc)
	out := tvState{pcCond: newCond}
	for r := range 16 {
		mv, err := c.mergeVal(useSrc, src.regs[r], dst.regs[r])
		if err != nil {
			return nil, fmt.Errorf("reg %d: %w", r, err)
		}
		out.regs[r] = mv
	}
	out.flags = c.iteFlags(useSrc, src.flags, dst.flags)
	out.mem.outCount = c.iteBV(useSrc, src.mem.outCount, dst.mem.outCount)
	out.mem.outSum = c.iteBV(useSrc, src.mem.outSum, dst.mem.outSum)
	out.mem.outI64 = c.iteBV(useSrc, src.mem.outI64, dst.mem.outI64)
	out.mem.outNullsWord = c.iteBV(useSrc, src.mem.outNullsWord, dst.mem.outNullsWord)
	out.mem.spill = make(map[int]string, len(dst.mem.spill)+len(src.mem.spill))
	for k, dv := range dst.mem.spill {
		sv, ok := src.mem.spill[k]
		if !ok {
			sv = bvZero
		}
		out.mem.spill[k] = c.iteBV(useSrc, sv, dv)
	}
	for k, sv := range src.mem.spill {
		if _, ok := dst.mem.spill[k]; !ok {
			out.mem.spill[k] = c.iteBV(useSrc, sv, bvZero)
		}
	}
	return &out, nil
}

func (c *smtCtx) loadFromArgs(off uint32, inp *tvInputs, mem *tvMem) (tvVal, error) {
	switch {
	case off == offRowCount:
		return bvVal(inp.rowCount), nil
	case off == offOutCount:
		return bvVal(mem.outCount), nil
	case off == offOutSum:
		return bvVal(mem.outSum), nil
	case off == offSpill:
		return tvVal{kind: ptrSpill, bv: inp.ptrSpillAddr}, nil
	case off == offOutI64Ptr:
		return tvVal{kind: ptrOutI64, bv: inp.ptrOutI64Addr}, nil
	case off == offOutNullsPtr:
		return tvVal{kind: ptrOutNulls, bv: inp.ptrOutNullsAddr}, nil
	case off >= offCols && off < offColNulls && (off-offCols)%8 == 0:
		idx := int((off - offCols) / 8)
		return tvVal{kind: ptrCol, ptrIdx: idx, bv: inp.ptrColAddr[idx]}, nil
	case off >= offColNulls && off < offOutCount && (off-offColNulls)%8 == 0:
		idx := int((off - offColNulls) / 8)
		return tvVal{kind: ptrColNull, ptrIdx: idx, bv: inp.ptrColNullAddr[idx]}, nil
	default:
		return tvVal{}, fmt.Errorf("unsupported batchArgs load offset %d", off)
	}
}

func (c *smtCtx) storeToArgs(off uint32, val string, mem *tvMem) error {
	switch off {
	case offOutCount:
		mem.outCount = val
		return nil
	case offOutSum:
		mem.outSum = val
		return nil
	default:
		return fmt.Errorf("unsupported batchArgs store offset %d", off)
	}
}

func (c *smtCtx) loadPtr(base tvVal, byteOff uint64, inp *tvInputs, mem *tvMem) (tvVal, error) {
	switch base.kind {
	case ptrArgs:
		return c.loadFromArgs(uint32(byteOff), inp, mem)
	case ptrSpill:
		if byteOff%8 != 0 {
			return tvVal{}, fmt.Errorf("unaligned spill load offset %d", byteOff)
		}
		v, ok := mem.spill[int(byteOff/8)]
		if !ok {
			v = bvZero
		}
		return bvVal(v), nil
	case ptrCol:
		return bvVal(inp.cols[base.ptrIdx]), nil
	case ptrColNull:
		return bvVal(inp.colNullWords[base.ptrIdx]), nil
	case ptrOutI64:
		return bvVal(mem.outI64), nil
	case ptrOutNulls:
		return bvVal(mem.outNullsWord), nil
	default:
		return tvVal{}, fmt.Errorf("load from non-pointer kind %d", base.kind)
	}
}

func (c *smtCtx) storePtr(base tvVal, byteOff uint64, val string, mem *tvMem) error {
	switch base.kind {
	case ptrArgs:
		return c.storeToArgs(uint32(byteOff), val, mem)
	case ptrSpill:
		if byteOff%8 != 0 {
			return fmt.Errorf("unaligned spill store offset %d", byteOff)
		}
		mem.spill[int(byteOff/8)] = val
		return nil
	case ptrOutI64:
		mem.outI64 = val
		return nil
	case ptrOutNulls:
		mem.outNullsWord = val
		return nil
	default:
		return fmt.Errorf("store to non-pointer kind %d", base.kind)
	}
}

func newTVInputs(c *smtCtx, p *Program, withNulls bool) *tvInputs {
	nonNullPtr := func(name string) string {
		s := c.declBV64(name)
		c.assertExpr(fmt.Sprintf("(distinct %s %s)", s, bvZero))
		return s
	}
	inp := &tvInputs{
		ptrArgsAddr:     nonNullPtr("ptr_args"),
		ptrSpillAddr:    nonNullPtr("ptr_spill"),
		ptrOutI64Addr:   nonNullPtr("ptr_out_i64"),
		ptrOutNullsAddr: nonNullPtr("ptr_out_nulls"),
		row:             c.declBV64("row"),
		rowCount:        c.declBV64("row_count"),
		initOutCount:    c.declBV64("init_out_count"),
		initOutSum:      c.declBV64("init_out_sum"),
		initNullsWord:   c.declBV64("init_out_nulls_word"),
	}
	// row < row_count (and row_count > 0 so we enter the loop iteration).
	c.assertExpr(fmt.Sprintf("(bvult %s %s)", inp.row, inp.rowCount))
	// Out nulls word starts with bit (row & 63) cleared.
	c.assertExpr(fmt.Sprintf("(= (bvand (bvlshr %s (bvand %s %s)) %s) %s)", inp.initNullsWord, inp.row, bvMask63, bvOne, bvZero))
	for i := range p.NumCols {
		inp.cols[i] = c.declBV64(fmt.Sprintf("col%d", i))
		inp.ptrColAddr[i] = nonNullPtr(fmt.Sprintf("ptr_col%d", i))
		if withNulls {
			inp.ptrColNullAddr[i] = nonNullPtr(fmt.Sprintf("ptr_col_null%d", i))
			inp.colNullBits[i] = c.declBool(fmt.Sprintf("n%d", i))
			inp.colNullWords[i] = c.declBV64(fmt.Sprintf("col_null_word%d", i))
			c.assertExpr(fmt.Sprintf("(= (bvand (bvlshr %s (bvand %s %s)) %s) (ite %s %s %s))",
				inp.colNullWords[i], inp.row, bvMask63, bvOne, inp.colNullBits[i], bvOne, bvZero))
		} else {
			inp.ptrColNullAddr[i] = bvZero
			inp.colNullBits[i] = "false"
			inp.colNullWords[i] = bvZero
		}
	}
	return inp
}

// --- Independent IR Symbolic Lifter ---

func liftIR(c *smtCtx, p *Program, inp *tvInputs) (outVal string, outNull string, err error) {
	vals := make([]string, len(p.Nodes))
	nulls := make([]string, len(p.Nodes))
	for i, n := range p.Nodes {
		switch n.Op {
		case OpColRef:
			vals[i] = inp.cols[n.Col]
			nulls[i] = inp.colNullBits[n.Col]
		case OpConstI64:
			vals[i] = bvLit(uint64(n.Imm))
			nulls[i] = "false"
		case OpNeg:
			vals[i] = c.bvNeg(vals[n.A])
			nulls[i] = nulls[n.A]
		case OpAbs:
			isNeg := c.defBool(fmt.Sprintf("(bvslt %s %s)", vals[n.A], bvZero))
			vals[i] = c.iteBV(isNeg, c.bvNeg(vals[n.A]), vals[n.A])
			nulls[i] = nulls[n.A]
		case OpAdd:
			vals[i] = c.bvAdd(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpSub:
			vals[i] = c.bvSub(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpMul:
			vals[i] = c.bvMul(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpBitAnd:
			vals[i] = c.bvAnd(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpBitOr:
			vals[i] = c.bvOr(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpBitXor:
			vals[i] = c.bvXor(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpShl:
			vals[i] = c.bvShl(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpShr:
			vals[i] = c.bvAShr(vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpEq:
			vals[i] = c.boolBV(c.bEq(vals[n.A], vals[n.B]))
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpNe:
			vals[i] = c.boolBV(c.bNe(vals[n.A], vals[n.B]))
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpLt:
			vals[i] = c.boolBV(c.defBool(fmt.Sprintf("(bvslt %s %s)", vals[n.A], vals[n.B])))
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpLe:
			vals[i] = c.boolBV(c.defBool(fmt.Sprintf("(bvsle %s %s)", vals[n.A], vals[n.B])))
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpGt:
			vals[i] = c.boolBV(c.defBool(fmt.Sprintf("(bvsgt %s %s)", vals[n.A], vals[n.B])))
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpGe:
			vals[i] = c.boolBV(c.defBool(fmt.Sprintf("(bvsge %s %s)", vals[n.A], vals[n.B])))
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpMin2:
			lt := c.defBool(fmt.Sprintf("(bvsle %s %s)", vals[n.A], vals[n.B]))
			vals[i] = c.iteBV(lt, vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpMax2:
			gt := c.defBool(fmt.Sprintf("(bvsge %s %s)", vals[n.A], vals[n.B]))
			vals[i] = c.iteBV(gt, vals[n.A], vals[n.B])
			nulls[i] = c.bOr(nulls[n.A], nulls[n.B])
		case OpInBitset64:
			d := c.bvSub(vals[n.A], bvLit(uint64(n.Imm)))
			inRange := c.defBool(fmt.Sprintf("(bvult %s %s)", d, bvLit(64)))
			bit := c.bvAnd(c.bvLShr(bvLit(n.Mask), d), bvOne)
			vals[i] = c.iteBV(inRange, bit, bvZero)
			nulls[i] = nulls[n.A]
		case OpDivConst:
			vals[i] = c.bvMagicDiv(vals[n.A], n.Imm)
			nulls[i] = nulls[n.A]
		case OpModConst:
			if n.Imm == -1 || n.Imm == 1 {
				vals[i] = bvZero
			} else if n.Imm == math.MinInt64 {
				isMin := c.bEq(vals[n.A], bvLit(uint64(n.Imm)))
				vals[i] = c.iteBV(isMin, bvZero, vals[n.A])
			} else {
				q := c.bvMagicDiv(vals[n.A], n.Imm)
				vals[i] = c.bvSub(vals[n.A], c.bvMul(q, bvLit(uint64(n.Imm))))
			}
			nulls[i] = nulls[n.A]
		case OpNot:
			vals[i] = c.bvXor(vals[n.A], bvOne)
			nulls[i] = nulls[n.A]
		case OpAnd:
			aF := c.bAnd(c.bNot(nulls[n.A]), c.bEq(vals[n.A], bvZero))
			bF := c.bAnd(c.bNot(nulls[n.B]), c.bEq(vals[n.B], bvZero))
			anyF := c.bOr(aF, bF)
			anyN := c.bOr(nulls[n.A], nulls[n.B])
			vals[i] = c.iteBV(anyF, bvZero, c.iteBV(anyN, bvZero, c.bvAnd(vals[n.A], vals[n.B])))
			nulls[i] = c.iteBool(anyF, "false", anyN)
		case OpOr:
			aT := c.bAnd(c.bNot(nulls[n.A]), c.bvNZ(vals[n.A]))
			bT := c.bAnd(c.bNot(nulls[n.B]), c.bvNZ(vals[n.B]))
			anyT := c.bOr(aT, bT)
			anyN := c.bOr(nulls[n.A], nulls[n.B])
			vals[i] = c.iteBV(anyT, bvOne, bvZero)
			nulls[i] = c.iteBool(anyT, "false", anyN)
		case OpSelect:
			condT := c.bAnd(c.bNot(nulls[n.A]), c.bvNZ(vals[n.A]))
			vals[i] = c.iteBV(condT, vals[n.B], vals[n.C])
			nulls[i] = c.iteBool(condT, nulls[n.B], nulls[n.C])
		case OpBetween:
			ge := c.defBool(fmt.Sprintf("(bvsge %s %s)", vals[n.A], vals[n.B]))
			le := c.defBool(fmt.Sprintf("(bvsle %s %s)", vals[n.A], vals[n.C]))
			gN := c.bOr(nulls[n.A], nulls[n.B])
			lN := c.bOr(nulls[n.A], nulls[n.C])
			gF := c.bAnd(c.bNot(gN), c.bNot(ge))
			lF := c.bAnd(c.bNot(lN), c.bNot(le))
			anyF := c.bOr(gF, lF)
			anyN := c.bOr(gN, lN)
			vals[i] = c.iteBV(anyF, bvZero, c.iteBV(anyN, bvZero, bvOne))
			nulls[i] = c.iteBool(anyF, "false", anyN)
		case OpCoalesce:
			aOK := c.bNot(nulls[n.A])
			vals[i] = c.iteBV(aOK, vals[n.A], vals[n.B])
			nulls[i] = c.iteBool(aOK, "false", nulls[n.B])
		case OpNullIf:
			eq := c.bAnd(c.bAnd(c.bNot(nulls[n.A]), c.bNot(nulls[n.B])), c.bEq(vals[n.A], vals[n.B]))
			vals[i] = c.iteBV(eq, bvZero, vals[n.A])
			nulls[i] = c.iteBool(eq, "true", nulls[n.A])
		case OpIsDistinctFrom:
			bothN := c.bAnd(nulls[n.A], nulls[n.B])
			diffN := c.bNe(nulls[n.A], nulls[n.B])
			diffV := c.bNe(vals[n.A], vals[n.B])
			vals[i] = c.boolBV(c.iteBool(bothN, "false", c.bOr(diffN, diffV)))
			nulls[i] = "false"
		case OpIsNull:
			vals[i] = c.boolBV(nulls[n.A])
			nulls[i] = "false"
		case OpIsNotNull:
			vals[i] = c.boolBV(c.bNot(nulls[n.A]))
			nulls[i] = "false"
		default:
			return "", "", fmt.Errorf("unsupported IR op %d in liftIR", n.Op)
		}
	}
	return vals[p.ValueNode], nulls[p.ValueNode], nil
}

// --- Independent ARM64 Machine Code Symbolic Lifter ---

func findARM64ScalarLoop(words []uint32) (loopHead, backBranch int, err error) {
	// Locate the backward B.cond branch for the scalar 1x loop (preceded by ADD X1,X1,#1; CMP X1,X2).
	for pc := 2; pc < len(words)-1; pc++ {
		w := words[pc]
		if (w&0xFF000010) == 0x54000000 && (w&15) == 11 { // B.LT
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target < pc && words[pc-2] == 0x91000421 && words[pc-1] == 0xEB02003F {
				return target, pc, nil
			}
		}
	}
	return 0, 0, fmt.Errorf("scalar ARM64 loop not found")
}

func decodeARM64BitmaskUBFM(w uint32) (immr, imms uint32) {
	return (w >> 16) & 63, (w >> 10) & 63
}

func liftARM64Loop(c *smtCtx, words []uint32, inp *tvInputs) (*tvState, error) {
	loopHead, backBranch, err := findARM64ScalarLoop(words)
	if err != nil {
		return nil, err
	}
	if len(words) == 0 || words[len(words)-1] != 0xD65F03C0 {
		return nil, fmt.Errorf("ARM64 stream missing RET")
	}

	readReg := func(st *tvState, r uint32) tvVal {
		if r == 31 {
			return bvVal(bvZero)
		}
		return st.regs[r]
	}
	writeReg := func(st *tvState, r uint32, v tvVal) error {
		if r == 31 {
			return nil
		}
		if r >= 16 {
			return fmt.Errorf("write to unexpected ARM64 reg X%d", r)
		}
		st.regs[r] = v
		return nil
	}

	// Execute one instruction at pc, returning optional (nextPC, cond, takenPC, takenCond).
	execOne := func(pc int, st *tvState) (fallPC int, fallSt *tvState, takenPC int, takenSt *tvState, err error) {
		w := words[pc]
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31
		fallSt = st
		fallPC = pc + 1
		takenPC = -1

		switch {
		// MOVZ / MOVK / MOVN (64-bit)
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
			mask := bvLit(^(uint64(0xFFFF) << hw))
			nv := c.bvOr(c.bvAnd(cur, mask), bvLit(imm16<<hw))
			if err := writeReg(st, rd, bvVal(nv)); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFF800000) == 0x92800000: // MOVN
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			if err := writeReg(st, rd, bvVal(bvLit(^(imm16 << hw)))); err != nil {
				return 0, nil, -1, nil, err
			}

		// ADD Xd, Xn, #imm12
		case (w & 0xFFC00000) == 0x91000000:
			imm12 := uint64((w >> 10) & 0xFFF)
			a := readReg(st, rn)
			if a.kind != ptrNone {
				if err := writeReg(st, rd, tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: c.bvAdd(a.bv, bvLit(imm12))}); err != nil {
					return 0, nil, -1, nil, err
				}
			} else {
				if err := writeReg(st, rd, bvVal(c.bvAdd(a.bv, bvLit(imm12)))); err != nil {
					return 0, nil, -1, nil, err
				}
			}

		// SUB Xd, Xn, #imm12
		case (w & 0xFFC00000) == 0xD1000000:
			imm12 := uint64((w >> 10) & 0xFFF)
			a := readReg(st, rn)
			if err := writeReg(st, rd, bvVal(c.bvSub(a.bv, bvLit(imm12)))); err != nil {
				return 0, nil, -1, nil, err
			}

		// SUBS XZR, Xn, #imm12 (CMP imm)
		case (w & 0xFFC00000) == 0xF1000000:
			if rd != 31 {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d SUBS imm rd=%d != XZR", pc, rd)
			}
			imm12 := uint64((w >> 10) & 0xFFF)
			st.flags = c.subFlagsARM64(readReg(st, rn).bv, bvLit(imm12))

		// ADD Xd, Xn, Xm, LSL #imm6
		case (w & 0xFFE00000) == 0x8B000000:
			sh := (w >> 10) & 63
			a := readReg(st, rn)
			b := readReg(st, rm)
			bSh := b.bv
			if sh != 0 {
				bSh = c.bvShl(bSh, bvLit(uint64(sh)))
			}
			sum := c.bvAdd(a.bv, bSh)
			if a.kind != ptrNone && b.kind == ptrNone {
				if err := writeReg(st, rd, tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: sum}); err != nil {
					return 0, nil, -1, nil, err
				}
			} else if b.kind != ptrNone && a.kind == ptrNone && sh == 0 {
				if err := writeReg(st, rd, tvVal{kind: b.kind, ptrIdx: b.ptrIdx, bv: sum}); err != nil {
					return 0, nil, -1, nil, err
				}
			} else {
				if err := writeReg(st, rd, bvVal(sum)); err != nil {
					return 0, nil, -1, nil, err
				}
			}

		// SUB Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0xCB000000:
			if err := writeReg(st, rd, bvVal(c.bvSub(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		// AND Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x8A000000:
			if err := writeReg(st, rd, bvVal(c.bvAnd(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		// BIC Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x8A200000:
			if err := writeReg(st, rd, bvVal(c.bvAnd(readReg(st, rn).bv, c.bvNot(readReg(st, rm).bv)))); err != nil {
				return 0, nil, -1, nil, err
			}
		// ORR Xd, Xn, Xm (also MOV Xd, Xm when Rn=XZR)
		case (w & 0xFFE0FC00) == 0xAA000000:
			if rn == 31 {
				if err := writeReg(st, rd, readReg(st, rm)); err != nil {
					return 0, nil, -1, nil, err
				}
			} else {
				if err := writeReg(st, rd, bvVal(c.bvOr(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
					return 0, nil, -1, nil, err
				}
			}
		// EOR Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0xCA000000:
			if err := writeReg(st, rd, bvVal(c.bvXor(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		// MUL Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x9B007C00:
			if err := writeReg(st, rd, bvVal(c.bvMul(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		// MADD / MSUB Xd, Xn, Xm, Xa (o0 = bit 15)
		case (w & 0xFFE00000) == 0x9B000000:
			ra := (w >> 10) & 31
			prod := c.bvMul(readReg(st, rn).bv, readReg(st, rm).bv)
			var res string
			if ((w >> 15) & 1) == 0 {
				res = c.bvAdd(readReg(st, ra).bv, prod)
			} else {
				res = c.bvSub(readReg(st, ra).bv, prod)
			}
			if err := writeReg(st, rd, bvVal(res)); err != nil {
				return 0, nil, -1, nil, err
			}
		// SMULH Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x9B407C00:
			if err := writeReg(st, rd, bvVal(c.bvMulHiSigned(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		// SUBS XZR, Xn, Xm (CMP reg)
		case (w & 0xFFE0FC00) == 0xEB000000:
			if rd != 31 {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d SUBS reg rd=%d != XZR", pc, rd)
			}
			st.flags = c.subFlagsARM64(readReg(st, rn).bv, readReg(st, rm).bv)

		// Variable shifts: LSLV, LSRV, ASRV
		case (w & 0xFFE0FC00) == 0x9AC02000:
			if err := writeReg(st, rd, bvVal(c.bvShl(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFE0FC00) == 0x9AC02400:
			if err := writeReg(st, rd, bvVal(c.bvLShr(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}
		case (w & 0xFFE0FC00) == 0x9AC02800:
			if err := writeReg(st, rd, bvVal(c.bvAShr(readReg(st, rn).bv, readReg(st, rm).bv))); err != nil {
				return 0, nil, -1, nil, err
			}

		// UBFM Xd, Xn, #immr, #imms (covers LSR imm, UBFX, LSL imm)
		case (w & 0xFFC00000) == 0xD3400000:
			immr, imms := decodeARM64BitmaskUBFM(w)
			a := readReg(st, rn).bv
			var res string
			if imms == 63 {
				// LSR #immr
				res = c.bvLShr(a, bvLit(uint64(immr)))
			} else if imms >= immr {
				// UBFX #immr, width=(imms-immr+1)
				width := imms - immr + 1
				mask := (uint64(1) << width) - 1
				res = c.bvAnd(c.bvLShr(a, bvLit(uint64(immr))), bvLit(mask))
			} else {
				// LSL #(64-immr)
				res = c.bvShl(a, bvLit(uint64(64-immr)))
			}
			if err := writeReg(st, rd, bvVal(res)); err != nil {
				return 0, nil, -1, nil, err
			}

		// SBFM Xd, Xn, #immr, #imms (covers ASR imm)
		case (w & 0xFFC00000) == 0x93400000:
			immr, imms := decodeARM64BitmaskUBFM(w)
			if imms != 63 {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d unsupported SBFM immr=%d imms=%d", pc, immr, imms)
			}
			if err := writeReg(st, rd, bvVal(c.bvAShr(readReg(st, rn).bv, bvLit(uint64(immr))))); err != nil {
				return 0, nil, -1, nil, err
			}

		// BFM Xd, Xn, #immr, #imms (covers BFI1)
		case (w & 0xFFC00000) == 0xB3400000:
			immr, imms := decodeARM64BitmaskUBFM(w)
			if imms != 0 {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d unsupported BFM immr=%d imms=%d", pc, immr, imms)
			}
			lsb := (64 - immr) & 63
			bitMask := uint64(1) << lsb
			srcBit := c.bvAnd(readReg(st, rn).bv, bvOne)
			dstCleared := c.bvAnd(readReg(st, rd).bv, bvLit(^bitMask))
			res := c.bvOr(dstCleared, c.bvShl(srcBit, bvLit(uint64(lsb))))
			if err := writeReg(st, rd, bvVal(res)); err != nil {
				return 0, nil, -1, nil, err
			}

		// CSEL Xd, Xn, Xm, cond
		case (w & 0xFFE00C00) == 0x9A800000:
			cond := (w >> 12) & 15
			cb, err := c.evalARM64Cond(st.flags, cond)
			if err != nil {
				return 0, nil, -1, nil, err
			}
			nv := c.iteBV(cb, readReg(st, rn).bv, readReg(st, rm).bv)
			if err := writeReg(st, rd, bvVal(nv)); err != nil {
				return 0, nil, -1, nil, err
			}

		// CSINC Xd, Xn, Xm, cond (covers CSET)
		case (w & 0xFFE00C00) == 0x9A800400:
			cond := (w >> 12) & 15
			cb, err := c.evalARM64Cond(st.flags, cond)
			if err != nil {
				return 0, nil, -1, nil, err
			}
			nv := c.iteBV(cb, readReg(st, rn).bv, c.bvAdd(readReg(st, rm).bv, bvOne))
			if err := writeReg(st, rd, bvVal(nv)); err != nil {
				return 0, nil, -1, nil, err
			}

		// CSNEG Xd, Xn, Xm, cond (covers CNEG)
		case (w & 0xFFE00C00) == 0xDA800400:
			cond := (w >> 12) & 15
			cb, err := c.evalARM64Cond(st.flags, cond)
			if err != nil {
				return 0, nil, -1, nil, err
			}
			nv := c.iteBV(cb, readReg(st, rn).bv, c.bvNeg(readReg(st, rm).bv))
			if err := writeReg(st, rd, bvVal(nv)); err != nil {
				return 0, nil, -1, nil, err
			}

		// LDR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9400000:
			off := uint64(((w >> 10) & 0xFFF) << 3)
			v, err := c.loadPtr(readReg(st, rn), off, inp, &st.mem)
			if err != nil {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d LDR: %w", pc, err)
			}
			if err := writeReg(st, rd, v); err != nil {
				return 0, nil, -1, nil, err
			}

		// STR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9000000:
			off := uint64(((w >> 10) & 0xFFF) << 3)
			if err := c.storePtr(readReg(st, rn), off, readReg(st, rd).bv, &st.mem); err != nil {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d STR: %w", pc, err)
			}

		// LDR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8607800:
			v, err := c.loadPtr(readReg(st, rn), 0, inp, &st.mem)
			if err != nil {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d LDR idx: %w", pc, err)
			}
			if err := writeReg(st, rd, v); err != nil {
				return 0, nil, -1, nil, err
			}

		// STR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8207800:
			if err := c.storePtr(readReg(st, rn), 0, readReg(st, rd).bv, &st.mem); err != nil {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d STR idx: %w", pc, err)
			}

		// B #imm26
		case (w & 0xFC000000) == 0x14000000:
			imm := int32(w<<6) >> 6
			fallPC = -1
			fallSt = nil
			takenPC = pc + int(imm)
			takenSt = st

		// B.cond #imm19
		case (w & 0xFF000010) == 0x54000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			cond := w & 15
			cb, err := c.evalARM64Cond(st.flags, cond)
			if err != nil {
				return 0, nil, -1, nil, err
			}
			takenSt = st.clonePtr()
			takenSt.pcCond = c.bAnd(st.pcCond, cb)
			takenPC = target
			fallSt.pcCond = c.bAnd(st.pcCond, c.bNot(cb))

		// CBZ Xt, #imm19
		case (w & 0xFF000000) == 0xB4000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			cb := c.defBool(fmt.Sprintf("(= %s %s)", readReg(st, rd).bv, bvZero))
			takenSt = st.clonePtr()
			takenSt.pcCond = c.bAnd(st.pcCond, cb)
			takenPC = target
			fallSt.pcCond = c.bAnd(st.pcCond, c.bNot(cb))

		// CBNZ Xt, #imm19
		case (w & 0xFF000000) == 0xB5000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			cb := c.bvNZ(readReg(st, rd).bv)
			takenSt = st.clonePtr()
			takenSt.pcCond = c.bAnd(st.pcCond, cb)
			takenPC = target
			fallSt.pcCond = c.bAnd(st.pcCond, c.bNot(cb))

		default:
			return 0, nil, -1, nil, fmt.Errorf("pc=%d unsupported ARM64 instruction %#08x", pc, w)
		}
		return fallPC, fallSt, takenPC, takenSt, nil
	}

	// Build initial state at pc=0.
	initState := &tvState{
		pcCond: "true",
		flags:  tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		mem: tvMem{
			spill:        make(map[int]string),
			outCount:     inp.initOutCount,
			outSum:       inp.initOutSum,
			outI64:       bvZero,
			outNullsWord: inp.initNullsWord,
		},
	}
	for r := range 16 {
		initState.regs[r] = bvVal(bvZero)
	}
	initState.regs[0] = tvVal{kind: ptrArgs, bv: inp.ptrArgsAddr}

	// Walk prologue up to loopHead (taking the path that reaches the scalar tail loop).
	// For EmitARM64NoNull, prologue may include a 4x unrolled loop guarded by CMP/B.GE
	// jumping past the unrolled loop to scalar loopHead.
	pending := make(map[int]*tvState)
	pending[0] = initState
	for pc := 0; pc < loopHead; pc++ {
		st, ok := pending[pc]
		if !ok {
			continue
		}
		// Skip the CBZ X2, earlyRet taken edge (rowCount > 0 asserted in inp).
		w := words[pc]
		if (w&0xFF000000) == 0xB4000000 && (w&31) == 2 {
			next := st
			pending[pc+1], err = c.mergeState(pending[pc+1], next)
			if err != nil {
				return nil, err
			}
			continue
		}
		// If this is the guard entering the 4x unrolled loop, jump directly to loopHead
		// by skipping instructions inside the unrolled loop (handled by taking forward branch
		// targeting loopHead if present).
		fPC, fSt, tPC, tSt, err := execOne(pc, st)
		if err != nil {
			return nil, err
		}
		if fSt != nil && fPC >= 0 && fPC <= loopHead {
			pending[fPC], err = c.mergeState(pending[fPC], fSt)
			if err != nil {
				return nil, err
			}
		}
		if tSt != nil && tPC >= 0 && tPC <= loopHead {
			pending[tPC], err = c.mergeState(pending[tPC], tSt)
			if err != nil {
				return nil, err
			}
		}
	}

	entry := pending[loopHead]
	if entry == nil {
		return nil, fmt.Errorf("prologue did not reach ARM64 scalar loopHead=%d", loopHead)
	}
	// Reset row index and path condition for the symbolic iteration.
	entry.pcCond = "true"
	entry.regs[1] = bvVal(inp.row)

	// Symbolically execute ONE loop iteration from loopHead through backBranch (inclusive).
	iterPending := make(map[int]*tvState)
	iterPending[loopHead] = entry
	var exitSt *tvState
	for pc := loopHead; pc <= backBranch; pc++ {
		st, ok := iterPending[pc]
		if !ok {
			continue
		}
		// At the closing backward branch, the iteration has completed.
		if pc == backBranch {
			exitSt, err = c.mergeState(exitSt, st)
			if err != nil {
				return nil, err
			}
			continue
		}
		fPC, fSt, tPC, tSt, err := execOne(pc, st)
		if err != nil {
			return nil, err
		}
		if fSt != nil && fPC > pc && fPC <= backBranch {
			iterPending[fPC], err = c.mergeState(iterPending[fPC], fSt)
			if err != nil {
				return nil, err
			}
		}
		if tSt != nil {
			if tPC <= pc && tPC != loopHead {
				return nil, fmt.Errorf("unexpected backward branch pc=%d -> %d inside loop", pc, tPC)
			}
			if tPC > pc && tPC <= backBranch {
				iterPending[tPC], err = c.mergeState(iterPending[tPC], tSt)
				if err != nil {
					return nil, err
				}
			}
		}
	}
	if exitSt == nil {
		return nil, fmt.Errorf("ARM64 loop body produced no exit state")
	}
	return exitSt, nil
}

func (s *tvState) clonePtr() *tvState {
	cp := s.clone()
	return &cp
}

// --- Independent AMD64 Machine Code Symbolic Lifter ---

type x64TVInst struct {
	pc     int
	next   int
	op     string
	rd, rm uint8
	imm    uint64
	disp   uint32
	scale  uint8
	idx    uint8
	cond   uint8
	target int
	isSIB  bool
	isDisp bool
}

func decodeAMD64Stream(code []byte) ([]x64TVInst, map[int]int, error) {
	if len(code) == 0 || code[len(code)-1] != 0xC3 {
		return nil, nil, fmt.Errorf("AMD64 stream missing trailing RET")
	}
	var insts []x64TVInst
	offToIdx := make(map[int]int)
	pos := 0
	for pos < len(code)-1 {
		start := pos
		offToIdx[start] = len(insts)
		b0 := code[pos]

		// JMP rel32
		if b0 == 0xE9 {
			if pos+5 > len(code)-1 {
				return nil, nil, fmt.Errorf("pc=%d truncated JMP", start)
			}
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			insts = append(insts, x64TVInst{pc: start, next: pos + 5, op: "jmp", target: pos + 5 + int(rel)})
			pos += 5
			continue
		}
		// Jcc rel32
		if b0 == 0x0F && pos+6 <= len(code)-1 && code[pos+1] >= 0x80 && code[pos+1] <= 0x8F {
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			insts = append(insts, x64TVInst{pc: start, next: pos + 6, op: "jcc", cond: code[pos+1] & 0xF, target: pos + 6 + int(rel)})
			pos += 6
			continue
		}
		if b0 < 0x40 || b0 > 0x4F {
			return nil, nil, fmt.Errorf("pc=%d unsupported non-REX byte %#02x", start, b0)
		}
		rexR := (b0 >> 2) & 1
		rexX := (b0 >> 1) & 1
		rexB := b0 & 1
		pos++
		op := code[pos]
		pos++

		// MOV r64, imm64
		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			imm := binary.LittleEndian.Uint64(code[pos : pos+8])
			pos += 8
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "mov_imm", rd: rd, imm: imm})
			continue
		}
		// 0F xx
		if op == 0x0F {
			op2 := code[pos]
			m := code[pos+1]
			pos += 2
			mod := m >> 6
			reg := (rexR << 3) | ((m >> 3) & 7)
			rm := (rexB << 3) | (m & 7)
			if mod != 3 {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0F mod=%d", start, mod)
			}
			switch {
			case op2 == 0xAF:
				insts = append(insts, x64TVInst{pc: start, next: pos, op: "imul_rr", rd: reg, rm: rm})
			case op2 >= 0x40 && op2 <= 0x4F:
				insts = append(insts, x64TVInst{pc: start, next: pos, op: "cmov", cond: op2 & 0xF, rd: reg, rm: rm})
			case op2 >= 0x90 && op2 <= 0x9F:
				insts = append(insts, x64TVInst{pc: start, next: pos, op: "setcc", cond: op2 & 0xF, rd: rm})
			case op2 == 0xB6:
				insts = append(insts, x64TVInst{pc: start, next: pos, op: "movzx8", rd: reg, rm: rm})
			default:
				return nil, nil, fmt.Errorf("pc=%d unsupported 0F %#02x", start, op2)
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
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "add", rd: rm, rm: reg})
		case 0x09:
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "or", rd: rm, rm: reg})
		case 0x21:
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "and", rd: rm, rm: reg})
		case 0x29:
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "sub", rd: rm, rm: reg})
		case 0x31:
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "xor", rd: rm, rm: reg})
		case 0x39:
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "cmp", rd: rm, rm: reg})
		case 0x85:
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "test", rd: rm, rm: reg})
		case 0x83:
			sub := (m >> 3) & 7
			if sub != 0 {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0x83 /%d", start, sub)
			}
			imm := uint64(int64(int8(code[pos])))
			pos++
			insts = append(insts, x64TVInst{pc: start, next: pos, op: "add_imm8", rd: rm, imm: imm})
		case 0xC1:
			sub := (m >> 3) & 7
			imm := uint64(code[pos])
			pos++
			opName := map[uint8]string{4: "shl_imm", 5: "shr_imm", 7: "sar_imm"}[sub]
			if opName == "" {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0xC1 /%d", start, sub)
			}
			insts = append(insts, x64TVInst{pc: start, next: pos, op: opName, rd: rm, imm: imm})
		case 0xD3:
			sub := (m >> 3) & 7
			opName := map[uint8]string{4: "shl_cl", 5: "shr_cl", 7: "sar_cl"}[sub]
			if opName == "" {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0xD3 /%d", start, sub)
			}
			insts = append(insts, x64TVInst{pc: start, next: pos, op: opName, rd: rm})
		case 0xF7:
			sub := (m >> 3) & 7
			if sub == 3 {
				insts = append(insts, x64TVInst{pc: start, next: pos, op: "neg", rd: rm})
			} else if sub == 5 {
				insts = append(insts, x64TVInst{pc: start, next: pos, op: "imul1", rm: rm})
			} else {
				return nil, nil, fmt.Errorf("pc=%d unsupported 0xF7 /%d", start, sub)
			}
		case 0x8B, 0x89:
			isLoad := op == 0x8B
			opName := "store"
			if isLoad {
				opName = "load"
			}
			if mod == 3 {
				if isLoad {
					insts = append(insts, x64TVInst{pc: start, next: pos, op: "mov_rr", rd: reg, rm: rm})
				} else {
					insts = append(insts, x64TVInst{pc: start, next: pos, op: "mov_rr", rd: rm, rm: reg})
				}
			} else if mod == 2 {
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				insts = append(insts, x64TVInst{pc: start, next: pos, op: opName, rd: reg, rm: rm, disp: disp, isDisp: true})
			} else if mod == 0 && (m&7) == 4 {
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				insts = append(insts, x64TVInst{pc: start, next: pos, op: opName, rd: reg, rm: base, idx: idx, scale: scale, isSIB: true})
			} else {
				return nil, nil, fmt.Errorf("pc=%d unsupported MOV mod=%d", start, mod)
			}
		default:
			return nil, nil, fmt.Errorf("pc=%d unsupported AMD64 opcode %#02x", start, op)
		}
	}
	return insts, offToIdx, nil
}

func liftAMD64Loop(c *smtCtx, code []byte, inp *tvInputs) (*tvState, error) {
	insts, offToIdx, err := decodeAMD64Stream(code)
	if err != nil {
		return nil, err
	}
	// Find scalar 1x loop backward JL target.
	loopHeadIdx, backIdx := -1, -1
	for i := len(insts) - 1; i >= 0; i-- {
		ins := insts[i]
		if ins.op == "jcc" && ins.cond == 0xC && ins.target < ins.pc {
			ti, ok := offToIdx[ins.target]
			if !ok {
				return nil, fmt.Errorf("AMD64 back branch target %d not on boundary", ins.target)
			}
			// Check for scalar 1x step: ADD RSI, 1; CMP RSI, R8; JL.
			if i >= 2 && insts[i-2].op == "add_imm8" && insts[i-2].rd == 6 && insts[i-2].imm == 1 &&
				insts[i-1].op == "cmp" && insts[i-1].rd == 6 && insts[i-1].rm == 8 {
				loopHeadIdx = ti
				backIdx = i
				break
			}
		}
	}
	if loopHeadIdx < 0 {
		return nil, fmt.Errorf("scalar AMD64 loop not found")
	}

	execOne := func(idx int, st *tvState) (fallIdx int, fallSt *tvState, takenIdx int, takenSt *tvState, err error) {
		ins := insts[idx]
		fallIdx = idx + 1
		fallSt = st
		takenIdx = -1

		switch ins.op {
		case "mov_imm":
			st.regs[ins.rd] = bvVal(bvLit(ins.imm))
		case "mov_rr":
			st.regs[ins.rd] = st.regs[ins.rm]
		case "add":
			a, b := st.regs[ins.rd], st.regs[ins.rm]
			sum := c.bvAdd(a.bv, b.bv)
			st.flags = c.addFlagsX64(a.bv, b.bv)
			if a.kind != ptrNone && b.kind == ptrNone {
				st.regs[ins.rd] = tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: sum}
			} else if b.kind != ptrNone && a.kind == ptrNone {
				st.regs[ins.rd] = tvVal{kind: b.kind, ptrIdx: b.ptrIdx, bv: sum}
			} else {
				st.regs[ins.rd] = bvVal(sum)
			}
		case "add_imm8":
			a := st.regs[ins.rd]
			sum := c.bvAdd(a.bv, bvLit(ins.imm))
			st.flags = c.addFlagsX64(a.bv, bvLit(ins.imm))
			st.regs[ins.rd] = tvVal{kind: a.kind, ptrIdx: a.ptrIdx, bv: sum}
		case "sub":
			a, b := st.regs[ins.rd].bv, st.regs[ins.rm].bv
			st.flags = c.subFlagsX64(a, b)
			st.regs[ins.rd] = bvVal(c.bvSub(a, b))
		case "and":
			r := c.bvAnd(st.regs[ins.rd].bv, st.regs[ins.rm].bv)
			st.flags = c.logicFlagsX64(r)
			st.regs[ins.rd] = bvVal(r)
		case "or":
			r := c.bvOr(st.regs[ins.rd].bv, st.regs[ins.rm].bv)
			st.flags = c.logicFlagsX64(r)
			st.regs[ins.rd] = bvVal(r)
		case "xor":
			r := c.bvXor(st.regs[ins.rd].bv, st.regs[ins.rm].bv)
			st.flags = c.logicFlagsX64(r)
			st.regs[ins.rd] = bvVal(r)
		case "cmp":
			st.flags = c.subFlagsX64(st.regs[ins.rd].bv, st.regs[ins.rm].bv)
		case "test":
			st.flags = c.logicFlagsX64(c.bvAnd(st.regs[ins.rd].bv, st.regs[ins.rm].bv))
		case "imul_rr":
			st.regs[ins.rd] = bvVal(c.bvMul(st.regs[ins.rd].bv, st.regs[ins.rm].bv))
		case "imul1":
			a := st.regs[0].bv
			b := st.regs[ins.rm].bv
			st.regs[0] = bvVal(c.bvMul(a, b))
			st.regs[2] = bvVal(c.bvMulHiSigned(a, b))
		case "neg":
			a := st.regs[ins.rd].bv
			st.flags = c.subFlagsX64(bvZero, a)
			st.regs[ins.rd] = bvVal(c.bvNeg(a))
		case "shl_imm":
			st.regs[ins.rd] = bvVal(c.bvShl(st.regs[ins.rd].bv, bvLit(ins.imm)))
		case "shr_imm":
			st.regs[ins.rd] = bvVal(c.bvLShr(st.regs[ins.rd].bv, bvLit(ins.imm)))
		case "sar_imm":
			st.regs[ins.rd] = bvVal(c.bvAShr(st.regs[ins.rd].bv, bvLit(ins.imm)))
		case "shl_cl":
			st.regs[ins.rd] = bvVal(c.bvShl(st.regs[ins.rd].bv, st.regs[1].bv))
		case "shr_cl":
			st.regs[ins.rd] = bvVal(c.bvLShr(st.regs[ins.rd].bv, st.regs[1].bv))
		case "sar_cl":
			st.regs[ins.rd] = bvVal(c.bvAShr(st.regs[ins.rd].bv, st.regs[1].bv))
		case "setcc":
			cb, err := c.evalX64Cond(st.flags, ins.cond)
			if err != nil {
				return 0, nil, -1, nil, err
			}
			lowCleared := c.bvAnd(st.regs[ins.rd].bv, bvLit(^uint64(0xFF)))
			st.regs[ins.rd] = bvVal(c.bvOr(lowCleared, c.boolBV(cb)))
		case "movzx8":
			st.regs[ins.rd] = bvVal(c.bvAnd(st.regs[ins.rm].bv, bvLit(0xFF)))
		case "cmov":
			cb, err := c.evalX64Cond(st.flags, ins.cond)
			if err != nil {
				return 0, nil, -1, nil, err
			}
			st.regs[ins.rd] = bvVal(c.iteBV(cb, st.regs[ins.rm].bv, st.regs[ins.rd].bv))
		case "load":
			var off uint64
			if ins.isDisp {
				off = uint64(ins.disp)
			}
			v, err := c.loadPtr(st.regs[ins.rm], off, inp, &st.mem)
			if err != nil {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d load: %w", ins.pc, err)
			}
			st.regs[ins.rd] = v
		case "store":
			var off uint64
			if ins.isDisp {
				off = uint64(ins.disp)
			}
			if err := c.storePtr(st.regs[ins.rm], off, st.regs[ins.rd].bv, &st.mem); err != nil {
				return 0, nil, -1, nil, fmt.Errorf("pc=%d store: %w", ins.pc, err)
			}
		case "jmp":
			ti, ok := offToIdx[ins.target]
			if !ok {
				ti = len(insts)
			}
			fallIdx = -1
			fallSt = nil
			takenIdx = ti
			takenSt = st
		case "jcc":
			cb, err := c.evalX64Cond(st.flags, ins.cond)
			if err != nil {
				return 0, nil, -1, nil, err
			}
			ti, ok := offToIdx[ins.target]
			if !ok {
				ti = len(insts)
			}
			takenSt = st.clonePtr()
			takenSt.pcCond = c.bAnd(st.pcCond, cb)
			takenIdx = ti
			fallSt.pcCond = c.bAnd(st.pcCond, c.bNot(cb))
		default:
			return 0, nil, -1, nil, fmt.Errorf("pc=%d unsupported x64 op %s", ins.pc, ins.op)
		}
		return fallIdx, fallSt, takenIdx, takenSt, nil
	}

	initState := &tvState{
		pcCond: "true",
		flags:  tvFlags{z: "false", n: "false", cf: "false", v: "false"},
		mem: tvMem{
			spill:        make(map[int]string),
			outCount:     inp.initOutCount,
			outSum:       inp.initOutSum,
			outI64:       bvZero,
			outNullsWord: inp.initNullsWord,
		},
	}
	for r := range 16 {
		initState.regs[r] = bvVal(bvZero)
	}
	initState.regs[7] = tvVal{kind: ptrArgs, bv: inp.ptrArgsAddr} // RDI = argsPtr

	pending := make(map[int]*tvState)
	pending[0] = initState
	for i := 0; i < loopHeadIdx; i++ {
		st, ok := pending[i]
		if !ok {
			continue
		}
		ins := insts[i]
		// Skip the earlyRet JE when rowCount == 0 (we assume rowCount > 0).
		if ins.op == "jcc" && ins.cond == 0x4 && ins.target == len(code)-1 {
			pending[i+1], err = c.mergeState(pending[i+1], st)
			if err != nil {
				return nil, err
			}
			continue
		}
		fI, fSt, tI, tSt, err := execOne(i, st)
		if err != nil {
			return nil, err
		}
		if fSt != nil && fI >= 0 && fI <= loopHeadIdx {
			pending[fI], err = c.mergeState(pending[fI], fSt)
			if err != nil {
				return nil, err
			}
		}
		if tSt != nil && tI >= 0 && tI <= loopHeadIdx {
			pending[tI], err = c.mergeState(pending[tI], tSt)
			if err != nil {
				return nil, err
			}
		}
	}
	entry := pending[loopHeadIdx]
	if entry == nil {
		return nil, fmt.Errorf("prologue did not reach AMD64 scalar loopHeadIdx=%d", loopHeadIdx)
	}
	entry.pcCond = "true"
	entry.regs[6] = bvVal(inp.row) // RSI = row

	iterPending := make(map[int]*tvState)
	iterPending[loopHeadIdx] = entry
	var exitSt *tvState
	for i := loopHeadIdx; i <= backIdx; i++ {
		st, ok := iterPending[i]
		if !ok {
			continue
		}
		if i == backIdx {
			exitSt, err = c.mergeState(exitSt, st)
			if err != nil {
				return nil, err
			}
			continue
		}
		fI, fSt, tI, tSt, err := execOne(i, st)
		if err != nil {
			return nil, err
		}
		if fSt != nil && fI > i && fI <= backIdx {
			iterPending[fI], err = c.mergeState(iterPending[fI], fSt)
			if err != nil {
				return nil, err
			}
		}
		if tSt != nil {
			if tI <= i && tI != loopHeadIdx {
				return nil, fmt.Errorf("unexpected backward branch idx=%d -> %d inside AMD64 loop", i, tI)
			}
			if tI > i && tI <= backIdx {
				iterPending[tI], err = c.mergeState(iterPending[tI], tSt)
				if err != nil {
					return nil, err
				}
			}
		}
	}
	if exitSt == nil {
		return nil, fmt.Errorf("AMD64 loop body produced no exit state")
	}
	return exitSt, nil
}

// --- Translation Validation Program Catalog (>= 20 distinct programs) ---

type tvCase struct {
	name      string
	withNulls bool
	prog      *Program
}

func tvCases() []tvCase {
	proj := func(numCols int, nodes []Node, val int) *Program {
		return &Program{
			NumCols:    numCols,
			Nodes:      nodes,
			FilterNode: -1,
			ValueNode:  val,
			GroupCol:   -1,
			Sink:       SinkProjectI64,
		}
	}
	// projBool lifts a non-null bool root into int64 {0, 1} for SinkProjectI64.
	projBool := func(numCols int, nodes []Node, b int) *Program {
		c1 := int32(len(nodes))
		c0 := c1 + 1
		nodes = append(nodes,
			Node{Op: OpConstI64, Imm: 1},
			Node{Op: OpConstI64, Imm: 0},
			Node{Op: OpSelect, A: int32(b), B: c1, C: c0},
		)
		return proj(numCols, nodes, len(nodes)-1)
	}
	// proj3VL losslessly encodes a nullable 3VL bool root into int64 {FALSE=0, TRUE=1, NULL=2}.
	proj3VL := func(numCols int, nodes []Node, b int) *Program {
		c0 := int32(len(nodes))
		c1 := c0 + 1
		c2 := c0 + 2
		isN := c0 + 3
		tf := c0 + 4
		nodes = append(nodes,
			Node{Op: OpConstI64, Imm: 0},
			Node{Op: OpConstI64, Imm: 1},
			Node{Op: OpConstI64, Imm: 2},
			Node{Op: OpIsNull, A: int32(b)},
			Node{Op: OpSelect, A: int32(b), B: c1, C: c0},
			Node{Op: OpSelect, A: isN, B: c2, C: tf},
		)
		return proj(numCols, nodes, len(nodes)-1)
	}
	return []tvCase{
		{
			name: "add_sub_mul",
			prog: proj(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 7},
				{Op: OpAdd, A: 0, B: 1},
				{Op: OpSub, A: 0, B: 2},
				{Op: OpMul, A: 3, B: 4},
			}, 5),
		},
		{
			name: "neg_abs",
			prog: proj(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpNeg, A: 0},
				{Op: OpConstI64, Imm: 3},
				{Op: OpAdd, A: 1, B: 2},
				{Op: OpAbs, A: 3},
			}, 4),
		},
		{
			name: "bitwise_and_or_xor",
			prog: proj(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 0x55AA},
				{Op: OpBitAnd, A: 0, B: 1},
				{Op: OpBitXor, A: 0, B: 2},
				{Op: OpBitOr, A: 3, B: 4},
			}, 5),
		},
		{
			name: "shifts_var_and_const",
			prog: proj(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 3},
				{Op: OpShl, A: 0, B: 1},
				{Op: OpShr, A: 0, B: 2},
				{Op: OpBitXor, A: 3, B: 4},
			}, 5),
		},
		{
			name: "cmp_eq_ne",
			prog: projBool(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 42},
				{Op: OpEq, A: 0, B: 1},
				{Op: OpNe, A: 0, B: 2},
				{Op: OpOr, A: 3, B: 4},
			}, 5),
		},
		{
			name: "cmp_lt_le_gt_ge",
			prog: projBool(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 100},
				{Op: OpConstI64, Imm: -50},
				{Op: OpLt, A: 0, B: 1},
				{Op: OpLe, A: 0, B: 2},
				{Op: OpGt, A: 0, B: 3},
				{Op: OpGe, A: 0, B: 1},
				{Op: OpAnd, A: 4, B: 5},
				{Op: OpAnd, A: 6, B: 7},
				{Op: OpOr, A: 8, B: 9},
			}, 10),
		},
		{
			name: "min2_max2_clamp",
			prog: proj(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpConstI64, Imm: -10},
				{Op: OpConstI64, Imm: 10},
				{Op: OpMax2, A: 0, B: 1},
				{Op: OpMin2, A: 3, B: 2},
			}, 4),
		},
		{
			name: "in_bitset64",
			prog: projBool(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpInBitset64, A: 0, Imm: 10, Mask: (uint64(1) << 0) | (uint64(1) << 2) | (uint64(1) << 5) | (uint64(1) << 63)},
			}, 1),
		},
		{
			name: "div_const_7",
			prog: proj(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpDivConst, A: 0, Imm: 7},
			}, 1),
		},
		{
			name: "mod_const_10",
			prog: proj(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpModConst, A: 0, Imm: 10},
			}, 1),
		},
		{
			name: "div_const_neg3",
			prog: proj(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpDivConst, A: 0, Imm: -3},
			}, 1),
		},
		{
			name: "mod_const_neg7",
			prog: proj(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpModConst, A: 0, Imm: -7},
			}, 1),
		},
		{
			name: "div_mod_const_minint64",
			prog: proj(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpDivConst, A: 0, Imm: math.MinInt64},
				{Op: OpModConst, A: 0, Imm: math.MinInt64},
				{Op: OpAdd, A: 1, B: 2},
			}, 3),
		},
		{
			name: "select_branchless",
			prog: proj(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpGt, A: 0, B: 1},
				{Op: OpSub, A: 0, B: 1},
				{Op: OpSub, A: 1, B: 0},
				{Op: OpSelect, A: 2, B: 3, C: 4},
			}, 5),
		},
		{
			name: "bool_and_or_not",
			prog: projBool(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 0},
				{Op: OpConstI64, Imm: 10},
				{Op: OpGt, A: 0, B: 2},
				{Op: OpLt, A: 1, B: 3},
				{Op: OpEq, A: 0, B: 1},
				{Op: OpOr, A: 5, B: 6},
				{Op: OpAnd, A: 4, B: 7},
				{Op: OpNot, A: 8},
			}, 9),
		},
		{
			name: "between_nonnull",
			prog: projBool(1, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpConstI64, Imm: 5},
				{Op: OpConstI64, Imm: 100},
				{Op: OpBetween, A: 0, B: 1, C: 2},
			}, 3),
		},
		{
			name:      "nullable_3vl_and",
			withNulls: true,
			prog: proj3VL(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 0},
				{Op: OpConstI64, Imm: 10},
				{Op: OpGt, A: 0, B: 2},
				{Op: OpLt, A: 1, B: 3},
				{Op: OpAnd, A: 4, B: 5},
			}, 6),
		},
		{
			name:      "nullable_3vl_or",
			withNulls: true,
			prog: proj3VL(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 1},
				{Op: OpConstI64, Imm: 2},
				{Op: OpEq, A: 0, B: 2},
				{Op: OpEq, A: 1, B: 3},
				{Op: OpOr, A: 4, B: 5},
			}, 6),
		},
		{
			name:      "nullable_coalesce",
			withNulls: true,
			prog: proj(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpCoalesce, A: 0, B: 1},
			}, 2),
		},
		{
			name:      "nullable_nullif",
			withNulls: true,
			prog: proj(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpNullIf, A: 0, B: 1},
			}, 2),
		},
		{
			name:      "nullable_is_distinct_from",
			withNulls: true,
			prog: projBool(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpIsDistinctFrom, A: 0, B: 1},
			}, 2),
		},
		{
			name:      "nullable_select_coalesce_nullif",
			withNulls: true,
			prog: proj(2, []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpConstI64, Imm: 0},
				{Op: OpConstI64, Imm: 99},
				{Op: OpConstI64, Imm: -1},
				{Op: OpGt, A: 0, B: 2},
				{Op: OpCoalesce, A: 1, B: 3},
				{Op: OpNullIf, A: 0, B: 4},
				{Op: OpSelect, A: 5, B: 6, C: 7},
			}, 8),
		},
	}
}

func checkSMTProof(t *testing.T, z3Path, arch, name string, c *smtCtx, irVal, irNull, asmVal, asmNull string) {
	t.Helper()
	// Verify every magicdiv constant parameter tuple with an exact unbounded QF_LIA proof
	// covering all x in [-2^63, 2^63-1] and verifying zero 64-bit intermediate overflow.
	for _, md := range c.magicDiv {
		proveMagicDivLIA(t, z3Path, md)
	}
	// Strongest possible equivalence: null flags always match AND values match unconditionally.
	valEq := fmt.Sprintf("(= %s %s)", irVal, asmVal)
	nullEq := fmt.Sprintf("(= %s %s)", irNull, asmNull)
	c.assertExpr(fmt.Sprintf("(not (and %s %s))", nullEq, valEq))
	c.buf.WriteString("(check-sat)\n")

	out := runZ3(t, z3Path, c.buf.String())
	if out != "unsat" {
		c2 := c.buf.String() + "(get-model)\n"
		model := runZ3(t, z3Path, c2)
		t.Fatalf("[%s/%s] translation validation FAILED: z3 returned %q (want unsat)\nvalues ir=(%s,%s) asm=(%s,%s)\nmodel:\n%s",
			arch, name, out, irVal, irNull, asmVal, asmNull, model)
	}
}

func TestTranslationValidationARM64(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && (testing.Short() || !NativeJITSupported()) {
		t.Skip("skipping ARM64 translation validation under -short / nojit (run with REQUIRE_Z3=1 or full go test)")
	}
	z3Path := findZ3(t)
	cases := tvCases()
	validated := 0
	for _, tc := range cases {
		vp, err := VerifyIR(tc.prog)
		if err != nil {
			t.Fatalf("[%s] VerifyIR: %v", tc.name, err)
		}
		words, _, err := vp.EmitARM64()
		if err != nil {
			t.Fatalf("[%s] EmitARM64: %v", tc.name, err)
		}
		c := newSMTCtx()
		inp := newTVInputs(c, tc.prog, tc.withNulls)
		irVal, irNull, err := liftIR(c, tc.prog, inp)
		if err != nil {
			t.Fatalf("[%s] liftIR: %v", tc.name, err)
		}
		exitSt, err := liftARM64Loop(c, words, inp)
		if err != nil {
			t.Fatalf("[%s] liftARM64Loop: %v", tc.name, err)
		}
		asmVal := exitSt.mem.outI64
		asmNull := c.bvNZ(c.bvAnd(c.bvLShr(exitSt.mem.outNullsWord, inp.row), bvOne))
		checkSMTProof(t, z3Path, "arm64", tc.name, c, irVal, irNull, asmVal, asmNull)
		validated++
	}
	if validated < 15 {
		t.Fatalf("expected >= 15 ARM64 programs translation-validated UNSAT, got %d", validated)
	}
	t.Logf("ARM64 translation validation: %d/%d programs proved UNSAT across all 2^64 inputs", validated, len(cases))
}

func TestTranslationValidationAMD64(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && (testing.Short() || !NativeJITSupported()) {
		t.Skip("skipping AMD64 translation validation under -short / nojit (run with REQUIRE_Z3=1 or full go test)")
	}
	z3Path := findZ3(t)
	cases := tvCases()
	validated := 0
	for _, tc := range cases {
		vp, err := VerifyIR(tc.prog)
		if err != nil {
			t.Fatalf("[%s] VerifyIR: %v", tc.name, err)
		}
		code, err := vp.EmitAMD64()
		if err != nil {
			t.Fatalf("[%s] EmitAMD64: %v", tc.name, err)
		}
		c := newSMTCtx()
		inp := newTVInputs(c, tc.prog, tc.withNulls)
		irVal, irNull, err := liftIR(c, tc.prog, inp)
		if err != nil {
			t.Fatalf("[%s] liftIR: %v", tc.name, err)
		}
		exitSt, err := liftAMD64Loop(c, code, inp)
		if err != nil {
			t.Fatalf("[%s] liftAMD64Loop: %v", tc.name, err)
		}
		asmVal := exitSt.mem.outI64
		asmNull := c.bvNZ(c.bvAnd(c.bvLShr(exitSt.mem.outNullsWord, inp.row), bvOne))
		checkSMTProof(t, z3Path, "amd64", tc.name, c, irVal, irNull, asmVal, asmNull)
		validated++
	}
	if validated < 15 {
		t.Fatalf("expected >= 15 AMD64 programs translation-validated UNSAT, got %d", validated)
	}
	t.Logf("AMD64 translation validation: %d/%d programs proved UNSAT across all 2^64 inputs", validated, len(cases))
}

func TestVerifierConvergenceAndBounds(t *testing.T) {
	// 1. All legitimate emitters must converge cleanly and pass verification.
	p := &Program{
		NumCols: 2,
		Nodes: []Node{
			{Op: OpColRef, Col: 0},
			{Op: OpColRef, Col: 1},
			{Op: OpAdd, A: 0, B: 1},
			{Op: OpGt, A: 2, B: 0},
		},
		FilterNode: 3,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	if w, _, err := vp.EmitARM64(); err != nil || VerifyARM64Code(w) != nil {
		t.Fatalf("ARM64 scalar verify failed: %v", err)
	}
	if w, _, err := vp.EmitARM64NoNull(); err != nil || VerifyARM64Code(w) != nil {
		t.Fatalf("ARM64 nonull verify failed: %v", err)
	}
	if w, _, err := vp.EmitARM64NEON(); err != nil || VerifyARM64Code(w) != nil {
		t.Fatalf("ARM64 NEON verify failed: %v", err)
	}
	if c, err := vp.EmitAMD64(); err != nil || VerifyAMD64Code(c) != nil {
		t.Fatalf("AMD64 scalar verify failed: %v", err)
	}
	if c, err := vp.EmitAMD64NoNull(); err != nil || VerifyAMD64Code(c) != nil {
		t.Fatalf("AMD64 nonull verify failed: %v", err)
	}
	if c, err := vp.EmitAMD64AVX2(); err != nil || VerifyAMD64Code(c) != nil {
		t.Fatalf("AMD64 AVX2 verify failed: %v", err)
	}

	// 2. Corrupted/adversarial streams must be rejected with ErrVerifyRejected.
	badARM64 := []struct {
		name  string
		words []uint32
	}{
		{"unreachable_invalid_opcode", []uint32{0x14000002, 0xFFFFFFFF, a64RET}},          // B +2; INVALID; RET
		{"unreachable_svc", []uint32{0x14000002, 0xD4000001, a64RET}},                     // B +2; SVC; RET
		{"b_out_of_bounds_past_ret", []uint32{0x14000005, a64RET}},                        // B +5
		{"b_backward_disallowed", []uint32{0x14000000, a64RET}},                           // B 0
		{"cbz_out_of_bounds", []uint32{0xB4000063, a64RET}},                               // CBZ X3, +3
		{"bcond_negative_oob", []uint32{0x54FFFE0B, a64RET}},                              // B.LT -16
		{"forged_ptr_after_branch", []uint32{0xB4000043, 0xD2800024, 0xF9400085, a64RET}}, // CBZ X3,+2; MOVZ X4,#1; LDR X5,[X4]; RET
		{"three_back_branches", []uint32{
			0x91000421, 0xEB02003F, 0x54FFFFCB, // loop 1
			0x91000421, 0xEB02003F, 0x54FFFFCB, // loop 2
			0x91000421, 0xEB02003F, 0x54FFFFCB, // loop 3 (forbidden)
			a64RET,
		}},
	}
	for _, tc := range badARM64 {
		err := VerifyARM64Code(tc.words)
		if !errors.Is(err, ErrVerifyRejected) {
			t.Errorf("VerifyARM64Code(%s): got %v, want ErrVerifyRejected", tc.name, err)
		}
	}

	badAMD64 := []struct {
		name string
		code []byte
	}{
		{"jmp_consumes_final_ret", []byte{0xE9, 0x00, 0x00, 0x00, 0xC3}},                          // len=5, pos+5 == len(code)
		{"jcc_consumes_final_ret", []byte{0x0F, 0x84, 0x00, 0x00, 0x00, 0xC3}},                    // len=6, pos+6 == len(code)
		{"jmp_target_past_ret", []byte{0xE9, 0x10, 0x00, 0x00, 0x00, 0xC3}},                       // target=21 > 5
		{"unreachable_syscall_after_jmp", []byte{0xE9, 0x02, 0x00, 0x00, 0x00, 0x0F, 0x05, 0xC3}}, // JMP +2; SYSCALL; RET
		{"unreachable_ud2_after_jmp", []byte{0xE9, 0x02, 0x00, 0x00, 0x00, 0x0F, 0x0B, 0xC3}},     // JMP +2; UD2; RET
		{"jcc_negative_oob", []byte{0x0F, 0x8C, 0x00, 0xFF, 0xFF, 0xFF, 0xC3}},                    // JL -256
		{"forged_ptr_r9_after_load", []byte{
			0x49, 0xB9, 1, 0, 0, 0, 0, 0, 0, 0, // MOV R9, 1
			0x49, 0x8B, 0x81, 0, 0, 0, 0, // MOV RAX, [R9+0]
			0xC3,
		}},
		{"three_back_branches", []byte{
			0x48, 0x83, 0xC6, 0x01, 0x4C, 0x39, 0xC6, 0x0F, 0x8C, 0xF3, 0xFF, 0xFF, 0xFF, // loop 1
			0x48, 0x83, 0xC6, 0x01, 0x4C, 0x39, 0xC6, 0x0F, 0x8C, 0xF3, 0xFF, 0xFF, 0xFF, // loop 2
			0x48, 0x83, 0xC6, 0x01, 0x4C, 0x39, 0xC6, 0x0F, 0x8C, 0xF3, 0xFF, 0xFF, 0xFF, // loop 3
			0xC3,
		}},
	}
	for _, tc := range badAMD64 {
		err := VerifyAMD64Code(tc.code)
		if !errors.Is(err, ErrVerifyRejected) {
			t.Errorf("VerifyAMD64Code(%s): got %v, want ErrVerifyRejected", tc.name, err)
		}
	}
}
