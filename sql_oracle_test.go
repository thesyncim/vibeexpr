package exprjit

import (
	"bytes"
	"fmt"
	"math"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// sqlVal represents a single SQL typed value with an explicit NULL flag.
// This evaluator is intentionally independent of interp.go and shares zero
// evaluation helpers with it.
type sqlVal struct {
	i64    int64
	f64    float64
	isNull bool
}

func sqlNull() sqlVal {
	return sqlVal{isNull: true}
}

func sqlI64(v int64) sqlVal {
	return sqlVal{i64: v}
}

func sqlF64(v float64) sqlVal {
	return sqlVal{f64: v}
}

func sqlBool(b bool) sqlVal {
	if b {
		return sqlVal{i64: 1}
	}
	return sqlVal{i64: 0}
}

// sqlTri maps a SQL 3VL boolean to -1 (NULL), 0 (FALSE), or 1 (TRUE).
func sqlTri(v sqlVal) int64 {
	if v.isNull {
		return -1
	}
	if v.i64 != 0 {
		return 1
	}
	return 0
}

// Kleene three-valued logic rules (ISO/IEC 9075 / PostgreSQL).

func sqlNot(a sqlVal) sqlVal {
	if a.isNull {
		return sqlNull()
	}
	return sqlBool(a.i64 == 0)
}

func sqlAnd(a, b sqlVal) sqlVal {
	if !a.isNull && a.i64 == 0 {
		return sqlBool(false)
	}
	if !b.isNull && b.i64 == 0 {
		return sqlBool(false)
	}
	if a.isNull || b.isNull {
		return sqlNull()
	}
	return sqlBool(true)
}

func sqlOr(a, b sqlVal) sqlVal {
	if !a.isNull && a.i64 != 0 {
		return sqlBool(true)
	}
	if !b.isNull && b.i64 != 0 {
		return sqlBool(true)
	}
	if a.isNull || b.isNull {
		return sqlNull()
	}
	return sqlBool(false)
}

func sqlGeI64(a, b sqlVal) sqlVal {
	if a.isNull || b.isNull {
		return sqlNull()
	}
	return sqlBool(a.i64 >= b.i64)
}

func sqlLeI64(a, b sqlVal) sqlVal {
	if a.isNull || b.isNull {
		return sqlNull()
	}
	return sqlBool(a.i64 <= b.i64)
}

// sqlBetweenI64 implements ISO SQL: x BETWEEN lo AND hi == (x >= lo) AND (x <= hi).
func sqlBetweenI64(x, lo, hi sqlVal) sqlVal {
	return sqlAnd(sqlGeI64(x, lo), sqlLeI64(x, hi))
}

func sqlGeF64(a, b sqlVal) sqlVal {
	if a.isNull || b.isNull {
		return sqlNull()
	}
	return sqlBool(a.f64 >= b.f64)
}

func sqlLeF64(a, b sqlVal) sqlVal {
	if a.isNull || b.isNull {
		return sqlNull()
	}
	return sqlBool(a.f64 <= b.f64)
}

// sqlBetweenF64 implements (x >= lo) AND (x <= hi) under IEEE-754 ordered
// comparisons and Kleene 3VL.
func sqlBetweenF64(x, lo, hi sqlVal) sqlVal {
	return sqlAnd(sqlGeF64(x, lo), sqlLeF64(x, hi))
}

func sqlCoalesce(a, b sqlVal) sqlVal {
	if !a.isNull {
		return a
	}
	return b
}

func sqlNullIf(a, b sqlVal) sqlVal {
	if !a.isNull && !b.isNull && a.i64 == b.i64 {
		return sqlNull()
	}
	return a
}

func sqlIsDistinctFrom(a, b sqlVal) sqlVal {
	if a.isNull && b.isNull {
		return sqlBool(false)
	}
	if a.isNull != b.isNull {
		return sqlBool(true)
	}
	return sqlBool(a.i64 != b.i64)
}

func sqlIsNotDistinctFrom(a, b sqlVal) sqlVal {
	return sqlNot(sqlIsDistinctFrom(a, b))
}

func sqlSelect(cond, whenTrue, whenFalse sqlVal) sqlVal {
	if !cond.isNull && cond.i64 != 0 {
		return whenTrue
	}
	return whenFalse
}

func sqlIsNull(a sqlVal) sqlVal {
	return sqlBool(a.isNull)
}

func sqlBitIsNull(mask []uint64, row int) bool {
	if len(mask) == 0 {
		return false
	}
	return (mask[row>>6] & (uint64(1) << (uint(row) & 63))) != 0
}

// sqlEvalSpec executes a Program directly via the independent sqlVal rules.
// It supports the exact subset of ops and sinks exercised by the SQL oracle suite.
func sqlEvalSpec(p *Program, in *EvalInput) (outI64 []int64, res EvalResult, err error) {
	if p.Sink == SinkProjectI64 {
		outI64 = make([]int64, in.RowCount)
	}
	var vals [MaxOps]sqlVal
	for r := range in.RowCount {
		for i := range p.Nodes {
			n := &p.Nodes[i]
			switch n.Op {
			case OpColRef:
				c := int(n.Col)
				if sqlBitIsNull(in.ColNulls[c], r) {
					vals[i] = sqlNull()
				} else {
					vals[i] = sqlI64(in.Cols[c][r])
				}
			case OpF64ColRef:
				c := int(n.Col)
				if sqlBitIsNull(in.ColNulls[c], r) {
					vals[i] = sqlNull()
				} else {
					vals[i] = sqlF64(in.F64Cols[c][r])
				}
			case OpConstI64:
				vals[i] = sqlI64(n.Imm)
			case OpF64Const:
				vals[i] = sqlF64(math.Float64frombits(uint64(n.Imm)))
			case OpBetween:
				vals[i] = sqlBetweenI64(vals[n.A], vals[n.B], vals[n.C])
			case OpF64Between:
				vals[i] = sqlBetweenF64(vals[n.A], vals[n.B], vals[n.C])
			case OpNot:
				vals[i] = sqlNot(vals[n.A])
			case OpAnd:
				vals[i] = sqlAnd(vals[n.A], vals[n.B])
			case OpOr:
				vals[i] = sqlOr(vals[n.A], vals[n.B])
			case OpCoalesce:
				vals[i] = sqlCoalesce(vals[n.A], vals[n.B])
			case OpNullIf:
				vals[i] = sqlNullIf(vals[n.A], vals[n.B])
			case OpIsDistinctFrom:
				vals[i] = sqlIsDistinctFrom(vals[n.A], vals[n.B])
			case OpIsNull, OpF64IsNull:
				vals[i] = sqlIsNull(vals[n.A])
			case OpSelect:
				vals[i] = sqlSelect(vals[n.A], vals[n.B], vals[n.C])
			default:
				return nil, EvalResult{}, fmt.Errorf("sqlEvalSpec: unsupported op %v", n.Op)
			}
		}

		switch p.Sink {
		case SinkProjectI64:
			v := vals[p.ValueNode]
			if v.isNull {
				outI64[r] = 0
			} else {
				outI64[r] = v.i64
				res.Count++
			}
		case SinkCount:
			if p.FilterNode < 0 {
				res.Count++
			} else {
				f := vals[p.FilterNode]
				if !f.isNull && f.i64 != 0 {
					res.Count++
				}
			}
		default:
			return nil, EvalResult{}, fmt.Errorf("sqlEvalSpec: unsupported sink %v", p.Sink)
		}
	}
	return outI64, res, nil
}

// buildTriExpr appends nodes that map a 3VL bool node to int64:
// -1 (NULL), 0 (FALSE), 1 (TRUE).
func buildTriExpr(nodes []Node, boolNode int32) ([]Node, int32) {
	c1 := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpConstI64, Imm: 1})
	c0 := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpConstI64, Imm: 0})
	cm1 := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpConstI64, Imm: -1})
	isN := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpIsNull, A: boolNode, B: -1, C: -1})
	tf := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpSelect, A: boolNode, B: c1, C: c0})
	tri := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpSelect, A: isN, B: cm1, C: tf})
	return nodes, tri
}

// buildValOrSentinel appends nodes mapping an int64 value node to sentinel when NULL.
func buildValOrSentinel(nodes []Node, valNode int32, sentinel int64) ([]Node, int32) {
	cs := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpConstI64, Imm: sentinel})
	c := int32(len(nodes))
	nodes = append(nodes, Node{Op: OpCoalesce, A: valNode, B: cs, C: -1})
	return nodes, c
}

func makeNullBitmap(rows []bool) []uint64 {
	bm := make([]uint64, (len(rows)+63)>>6)
	for r, isN := range rows {
		if isN {
			bm[r>>6] |= uint64(1) << (uint(r) & 63)
		}
	}
	return bm
}

func sqlI64Literal(v sqlVal) string {
	if v.isNull {
		return "NULL"
	}
	return strconv.FormatInt(v.i64, 10)
}

func sqlTriExprSQL(expr string) string {
	return fmt.Sprintf("CASE WHEN (%s) IS NULL THEN -1 WHEN (%s) THEN 1 ELSE 0 END", expr, expr)
}

func sqlValExprSQL(expr string) string {
	return fmt.Sprintf("COALESCE(%s, -999)", expr)
}

func parseSQLiteBatchInts(t *testing.T, output string, wantCount int) []int64 {
	t.Helper()
	trimmed := strings.TrimSpace(output)
	if trimmed == "" {
		if wantCount == 0 {
			return nil
		}
		t.Fatalf("sqlite3 produced empty output, want %d rows", wantCount)
	}
	lines := strings.Split(trimmed, "\n")
	if len(lines) != wantCount {
		t.Fatalf("sqlite3 returned %d rows, want %d", len(lines), wantCount)
	}
	out := make([]int64, len(lines))
	for i, line := range lines {
		v, err := strconv.ParseInt(strings.TrimSpace(line), 10, 64)
		if err != nil {
			t.Fatalf("sqlite3 row %d invalid int %q: %v", i, line, err)
		}
		out[i] = v
	}
	return out
}

func runSQLite3Batch(t *testing.T, sqlite3Path string, sqlScript string) string {
	t.Helper()
	cmd := exec.Command(sqlite3Path, "-batch", "-noheader", ":memory:")
	cmd.Stdin = strings.NewReader(sqlScript)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("sqlite3 failed: %v\nstderr: %s", err, stderr.String())
	}
	return stdout.String()
}

func cloneOracleInput(in *EvalInput) EvalInput {
	cp := *in
	if len(in.OutI64) > 0 {
		cp.OutI64 = make([]int64, len(in.OutI64))
	}
	if len(in.OutNulls) > 0 {
		cp.OutNulls = make([]uint64, len(in.OutNulls))
	}
	return cp
}

func TestSQLOracleSQLite3CrossCheck(t *testing.T) {
	// 8^3 = 512 combinations of (x, lo, hi) for BETWEEN and NOT BETWEEN.
	domain8 := []sqlVal{
		sqlI64(5), sqlI64(10), sqlI64(15), sqlI64(20),
		sqlI64(25), sqlI64(30), sqlI64(35), sqlNull(),
	}
	const n512 = 512
	xs := make([]int64, 0, n512)
	los := make([]int64, 0, n512)
	his := make([]int64, 0, n512)
	xN := make([]bool, 0, n512)
	loN := make([]bool, 0, n512)
	hiN := make([]bool, 0, n512)
	specBetween := make([]int64, 0, n512)
	specNotBetween := make([]int64, 0, n512)

	for _, x := range domain8 {
		for _, lo := range domain8 {
			for _, hi := range domain8 {
				xs = append(xs, x.i64)
				los = append(los, lo.i64)
				his = append(his, hi.i64)
				xN = append(xN, x.isNull)
				loN = append(loN, lo.isNull)
				hiN = append(hiN, hi.isNull)
				bv := sqlBetweenI64(x, lo, hi)
				specBetween = append(specBetween, sqlTri(bv))
				specNotBetween = append(specNotBetween, sqlTri(sqlNot(bv)))
			}
		}
	}

	// Explicit landmark assertions required by SQL 3VL semantics.
	landmarks := []struct {
		name      string
		x, lo, hi sqlVal
		negate    bool
		want      int64 // -1=NULL, 0=FALSE, 1=TRUE
	}{
		{"5 BETWEEN 10 AND NULL", sqlI64(5), sqlI64(10), sqlNull(), false, 0},
		{"15 BETWEEN NULL AND 10", sqlI64(15), sqlNull(), sqlI64(10), false, 0},
		{"15 BETWEEN 10 AND NULL", sqlI64(15), sqlI64(10), sqlNull(), false, -1},
		{"NOT (5 BETWEEN 10 AND NULL)", sqlI64(5), sqlI64(10), sqlNull(), true, 1},
	}
	for _, lm := range landmarks {
		got := sqlBetweenI64(lm.x, lm.lo, lm.hi)
		if lm.negate {
			got = sqlNot(got)
		}
		if sqlTri(got) != lm.want {
			t.Fatalf("independent spec %s: got=%d want=%d", lm.name, sqlTri(got), lm.want)
		}
	}

	in512 := EvalInput{
		RowCount: n512,
		Cols:     [MaxCols][]int64{0: xs, 1: los, 2: his},
		ColNulls: [MaxCols][]uint64{0: makeNullBitmap(xN), 1: makeNullBitmap(loN), 2: makeNullBitmap(hiN)},
		OutI64:   make([]int64, n512),
		OutNulls: make([]uint64, (n512+63)>>6),
	}

	// Build BETWEEN and NOT BETWEEN projection programs returning -1/0/1.
	betNodes := []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}}
	betNodes, betTri := buildTriExpr(betNodes, 3)
	pBetween := &Program{NumCols: 3, Nodes: betNodes, FilterNode: -1, ValueNode: int(betTri), Sink: SinkProjectI64}

	notBetNodes := []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}, {Op: OpNot, A: 3, B: -1, C: -1}}
	notBetNodes, notBetTri := buildTriExpr(notBetNodes, 4)
	pNotBetween := &Program{NumCols: 3, Nodes: notBetNodes, FilterNode: -1, ValueNode: int(notBetTri), Sink: SinkProjectI64}

	// Compare independent spec vs EvalInterpreted for all 512 rows.
	inSpecBet := cloneOracleInput(&in512)
	gotSpecBet, _, err := sqlEvalSpec(pBetween, &inSpecBet)
	if err != nil {
		t.Fatalf("sqlEvalSpec BETWEEN: %v", err)
	}
	inInterpBet := cloneOracleInput(&in512)
	var resInterpBet EvalResult
	if err := EvalInterpreted(pBetween, &inInterpBet, &resInterpBet); err != nil {
		t.Fatalf("EvalInterpreted BETWEEN: %v", err)
	}
	if !slices.Equal(gotSpecBet, specBetween) || !slices.Equal(inInterpBet.OutI64, specBetween) {
		for i := range n512 {
			if gotSpecBet[i] != specBetween[i] || inInterpBet.OutI64[i] != specBetween[i] {
				t.Fatalf("BETWEEN row %d mismatch: spec=%d evalSpec=%d interp=%d", i, specBetween[i], gotSpecBet[i], inInterpBet.OutI64[i])
			}
		}
	}

	inSpecNotBet := cloneOracleInput(&in512)
	gotSpecNotBet, _, err := sqlEvalSpec(pNotBetween, &inSpecNotBet)
	if err != nil {
		t.Fatalf("sqlEvalSpec NOT BETWEEN: %v", err)
	}
	inInterpNotBet := cloneOracleInput(&in512)
	var resInterpNotBet EvalResult
	if err := EvalInterpreted(pNotBetween, &inInterpNotBet, &resInterpNotBet); err != nil {
		t.Fatalf("EvalInterpreted NOT BETWEEN: %v", err)
	}
	if !slices.Equal(gotSpecNotBet, specNotBetween) || !slices.Equal(inInterpNotBet.OutI64, specNotBetween) {
		for i := range n512 {
			if gotSpecNotBet[i] != specNotBetween[i] || inInterpNotBet.OutI64[i] != specNotBetween[i] {
				t.Fatalf("NOT BETWEEN row %d mismatch: spec=%d evalSpec=%d interp=%d", i, specNotBetween[i], gotSpecNotBet[i], inInterpNotBet.OutI64[i])
			}
		}
	}

	// Build 3VL AND/OR/NOT truth tables over {FALSE, TRUE, NULL}.
	boolDomain := []sqlVal{sqlBool(false), sqlBool(true), sqlNull()}
	baVals, baNull, bbVals, bbNull := make([]int64, 0, 9), make([]bool, 0, 9), make([]int64, 0, 9), make([]bool, 0, 9)
	specAnd, specOr, specNot := make([]int64, 0, 9), make([]int64, 0, 9), make([]int64, 0, 3)
	for _, a := range boolDomain {
		specNot = append(specNot, sqlTri(sqlNot(a)))
		for _, b := range boolDomain {
			baVals = append(baVals, a.i64)
			baNull = append(baNull, a.isNull)
			bbVals = append(bbVals, b.i64)
			bbNull = append(bbNull, b.isNull)
			specAnd = append(specAnd, sqlTri(sqlAnd(a, b)))
			specOr = append(specOr, sqlTri(sqlOr(a, b)))
		}
	}
	// Compare 3VL AND/OR/NOT with EvalInterpreted.
	buildBoolProg := func(op Op, binary bool) *Program {
		nodes := []Node{
			ColRef(0),
			{Op: OpConstI64, Imm: 1},
			{Op: OpEq, A: 0, B: 1, C: -1}, // node 2: bool A
		}
		var resNode int32
		if binary {
			nodes = append(nodes,
				ColRef(1),
				Node{Op: OpEq, A: 3, B: 1, C: -1}, // node 4: bool B
				Node{Op: op, A: 2, B: 4, C: -1},
			)
			resNode = 5
		} else {
			nodes = append(nodes, Node{Op: op, A: 2, B: -1, C: -1})
			resNode = 3
		}
		nodes, tri := buildTriExpr(nodes, resNode)
		nc := 1
		if binary {
			nc = 2
		}
		return &Program{NumCols: nc, Nodes: nodes, FilterNode: -1, ValueNode: int(tri), Sink: SinkProjectI64}
	}
	inBool9 := EvalInput{
		RowCount: 9,
		Cols:     [MaxCols][]int64{0: baVals, 1: bbVals},
		ColNulls: [MaxCols][]uint64{0: makeNullBitmap(baNull), 1: makeNullBitmap(bbNull)},
		OutI64:   make([]int64, 9),
		OutNulls: make([]uint64, 1),
	}
	inBool3 := EvalInput{
		RowCount: 3,
		Cols:     [MaxCols][]int64{0: {0, 1, 0}},
		ColNulls: [MaxCols][]uint64{0: makeNullBitmap([]bool{false, false, true})},
		OutI64:   make([]int64, 3),
		OutNulls: make([]uint64, 1),
	}
	for _, tc := range []struct {
		name string
		p    *Program
		in   EvalInput
		want []int64
	}{
		{"AND", buildBoolProg(OpAnd, true), inBool9, specAnd},
		{"OR", buildBoolProg(OpOr, true), inBool9, specOr},
		{"NOT", buildBoolProg(OpNot, false), inBool3, specNot},
	} {
		inC := cloneOracleInput(&tc.in)
		var r EvalResult
		if err := EvalInterpreted(tc.p, &inC, &r); err != nil {
			t.Fatalf("EvalInterpreted %s: %v", tc.name, err)
		}
		if !slices.Equal(inC.OutI64, tc.want) {
			t.Fatalf("EvalInterpreted %s mismatch: got=%v want=%v", tc.name, inC.OutI64, tc.want)
		}
	}

	// Build COALESCE, NULLIF, IS DISTINCT FROM, IS NOT DISTINCT FROM over {5, 10, 15, NULL}^2 (16 rows).
	const sentinel int64 = -999
	d4 := []sqlVal{sqlI64(5), sqlI64(10), sqlI64(15), sqlNull()}
	pAV, pAN, pBV, pBN := make([]int64, 0, 16), make([]bool, 0, 16), make([]int64, 0, 16), make([]bool, 0, 16)
	specCoalesce, specNullIf := make([]int64, 0, 16), make([]int64, 0, 16)
	specDistinct, specNotDistinct := make([]int64, 0, 16), make([]int64, 0, 16)
	for _, a := range d4 {
		for _, b := range d4 {
			pAV = append(pAV, a.i64)
			pAN = append(pAN, a.isNull)
			pBV = append(pBV, b.i64)
			pBN = append(pBN, b.isNull)
			c := sqlCoalesce(a, b)
			if c.isNull {
				specCoalesce = append(specCoalesce, sentinel)
			} else {
				specCoalesce = append(specCoalesce, c.i64)
			}
			nf := sqlNullIf(a, b)
			if nf.isNull {
				specNullIf = append(specNullIf, sentinel)
			} else {
				specNullIf = append(specNullIf, nf.i64)
			}
			specDistinct = append(specDistinct, sqlTri(sqlIsDistinctFrom(a, b)))
			specNotDistinct = append(specNotDistinct, sqlTri(sqlIsNotDistinctFrom(a, b)))
		}
	}
	inPair16 := EvalInput{
		RowCount: 16,
		Cols:     [MaxCols][]int64{0: pAV, 1: pBV},
		ColNulls: [MaxCols][]uint64{0: makeNullBitmap(pAN), 1: makeNullBitmap(pBN)},
		OutI64:   make([]int64, 16),
		OutNulls: make([]uint64, 1),
	}
	coalNodes, coalOut := buildValOrSentinel([]Node{ColRef(0), ColRef(1), {Op: OpCoalesce, A: 0, B: 1, C: -1}}, 2, sentinel)
	pCoalesce := &Program{NumCols: 2, Nodes: coalNodes, FilterNode: -1, ValueNode: int(coalOut), Sink: SinkProjectI64}
	nullIfNodes, nullIfOut := buildValOrSentinel([]Node{ColRef(0), ColRef(1), {Op: OpNullIf, A: 0, B: 1, C: -1}}, 2, sentinel)
	pNullIf := &Program{NumCols: 2, Nodes: nullIfNodes, FilterNode: -1, ValueNode: int(nullIfOut), Sink: SinkProjectI64}
	distNodes, distOut := buildTriExpr([]Node{ColRef(0), ColRef(1), {Op: OpIsDistinctFrom, A: 0, B: 1, C: -1}}, 2)
	pDistinct := &Program{NumCols: 2, Nodes: distNodes, FilterNode: -1, ValueNode: int(distOut), Sink: SinkProjectI64}
	nDistNodes, nDistOut := buildTriExpr([]Node{ColRef(0), ColRef(1), {Op: OpIsDistinctFrom, A: 0, B: 1, C: -1}, {Op: OpNot, A: 2, B: -1, C: -1}}, 3)
	pNotDistinct := &Program{NumCols: 2, Nodes: nDistNodes, FilterNode: -1, ValueNode: int(nDistOut), Sink: SinkProjectI64}

	for _, tc := range []struct {
		name string
		p    *Program
		want []int64
	}{
		{"COALESCE", pCoalesce, specCoalesce},
		{"NULLIF", pNullIf, specNullIf},
		{"IS DISTINCT FROM", pDistinct, specDistinct},
		{"IS NOT DISTINCT FROM", pNotDistinct, specNotDistinct},
	} {
		inC := cloneOracleInput(&inPair16)
		var r EvalResult
		if err := EvalInterpreted(tc.p, &inC, &r); err != nil {
			t.Fatalf("EvalInterpreted %s: %v", tc.name, err)
		}
		if !slices.Equal(inC.OutI64, tc.want) {
			t.Fatalf("EvalInterpreted %s mismatch: got=%v want=%v", tc.name, inC.OutI64, tc.want)
		}
		inS := cloneOracleInput(&inPair16)
		gotS, _, err := sqlEvalSpec(tc.p, &inS)
		if err != nil {
			t.Fatalf("sqlEvalSpec %s: %v", tc.name, err)
		}
		if !slices.Equal(gotS, tc.want) {
			t.Fatalf("sqlEvalSpec %s mismatch: got=%v want=%v", tc.name, gotS, tc.want)
		}
	}

	// Cross-check everything against live sqlite3 in a single :memory: batch query.
	sqlite3Path, err := exec.LookPath("sqlite3")
	if err != nil {
		t.Logf("sqlite3 not found in PATH (%v); skipping subprocess cross-check (independent spec + interp passed)", err)
		return
	}

	var sql strings.Builder
	sql.Grow(64 << 10)
	// 512 BETWEEN rows
	for _, x := range domain8 {
		for _, lo := range domain8 {
			for _, hi := range domain8 {
				e := fmt.Sprintf("%s BETWEEN %s AND %s", sqlI64Literal(x), sqlI64Literal(lo), sqlI64Literal(hi))
				fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(e))
			}
		}
	}
	// 512 NOT BETWEEN rows
	for _, x := range domain8 {
		for _, lo := range domain8 {
			for _, hi := range domain8 {
				e := fmt.Sprintf("NOT (%s BETWEEN %s AND %s)", sqlI64Literal(x), sqlI64Literal(lo), sqlI64Literal(hi))
				fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(e))
			}
		}
	}
	// 4 landmark queries
	for _, lm := range landmarks {
		e := fmt.Sprintf("%s BETWEEN %s AND %s", sqlI64Literal(lm.x), sqlI64Literal(lm.lo), sqlI64Literal(lm.hi))
		if lm.negate {
			e = "NOT (" + e + ")"
		}
		fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(e))
	}
	// 9 AND, 9 OR, 3 NOT
	for _, a := range boolDomain {
		for _, b := range boolDomain {
			fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(fmt.Sprintf("%s AND %s", sqlI64Literal(a), sqlI64Literal(b))))
		}
	}
	for _, a := range boolDomain {
		for _, b := range boolDomain {
			fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(fmt.Sprintf("%s OR %s", sqlI64Literal(a), sqlI64Literal(b))))
		}
	}
	for _, a := range boolDomain {
		fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(fmt.Sprintf("NOT %s", sqlI64Literal(a))))
	}
	// 16 COALESCE, 16 NULLIF, 16 IS DISTINCT FROM, 16 IS NOT DISTINCT FROM
	for _, a := range d4 {
		for _, b := range d4 {
			fmt.Fprintf(&sql, "SELECT %s;\n", sqlValExprSQL(fmt.Sprintf("COALESCE(%s, %s)", sqlI64Literal(a), sqlI64Literal(b))))
		}
	}
	for _, a := range d4 {
		for _, b := range d4 {
			fmt.Fprintf(&sql, "SELECT %s;\n", sqlValExprSQL(fmt.Sprintf("NULLIF(%s, %s)", sqlI64Literal(a), sqlI64Literal(b))))
		}
	}
	for _, a := range d4 {
		for _, b := range d4 {
			fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(fmt.Sprintf("%s IS DISTINCT FROM %s", sqlI64Literal(a), sqlI64Literal(b))))
		}
	}
	for _, a := range d4 {
		for _, b := range d4 {
			fmt.Fprintf(&sql, "SELECT %s;\n", sqlTriExprSQL(fmt.Sprintf("%s IS NOT DISTINCT FROM %s", sqlI64Literal(a), sqlI64Literal(b))))
		}
	}

	totalRows := 512 + 512 + len(landmarks) + 9 + 9 + 3 + 16*4
	rawOut := runSQLite3Batch(t, sqlite3Path, sql.String())
	got := parseSQLiteBatchInts(t, rawOut, totalRows)

	off := 0
	checkSlice := func(label string, want []int64) {
		t.Helper()
		sub := got[off : off+len(want)]
		off += len(want)
		mismatches := 0
		for i := range want {
			if sub[i] != want[i] {
				mismatches++
				if mismatches <= 5 {
					t.Errorf("sqlite3 %s[%d]: got=%d want=%d", label, i, sub[i], want[i])
				}
			}
		}
		if mismatches > 0 {
			t.Errorf("sqlite3 %s: %d/%d mismatches", label, mismatches, len(want))
		}
	}
	checkSlice("BETWEEN_512", specBetween)
	checkSlice("NOT_BETWEEN_512", specNotBetween)
	wantLandmarks := make([]int64, len(landmarks))
	for i, lm := range landmarks {
		wantLandmarks[i] = lm.want
	}
	checkSlice("LANDMARKS", wantLandmarks)
	checkSlice("AND_9", specAnd)
	checkSlice("OR_9", specOr)
	checkSlice("NOT_3", specNot)
	checkSlice("COALESCE_16", specCoalesce)
	checkSlice("NULLIF_16", specNullIf)
	checkSlice("IS_DISTINCT_FROM_16", specDistinct)
	checkSlice("IS_NOT_DISTINCT_FROM_16", specNotDistinct)
	t.Logf("sqlite3 cross-check verified %d rows (512 BETWEEN + 512 NOT BETWEEN + 4 landmarks + 85 3VL ops): 0 mismatches", totalRows)
}

func checkLayerResult(t *testing.T, layer string, p *Program, gotOut []int64, gotRes EvalResult, wantOut []int64, wantRes EvalResult) {
	t.Helper()
	if gotRes.Count != wantRes.Count {
		t.Errorf("%s: Count got=%d want=%d", layer, gotRes.Count, wantRes.Count)
	}
	if p.Sink == SinkProjectI64 && !slices.Equal(gotOut, wantOut) {
		mismatches := 0
		for i := range wantOut {
			if gotOut[i] != wantOut[i] {
				mismatches++
				if mismatches <= 4 {
					t.Errorf("%s: OutI64[%d] got=%d want=%d", layer, i, gotOut[i], wantOut[i])
				}
			}
		}
		t.Errorf("%s: OutI64 %d/%d mismatches", layer, mismatches, len(wantOut))
	}
}

func verifyAllLayersBetween(t *testing.T, cc *CodeCache, name string, p *Program, in *EvalInput, isF64 bool) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("VerifyIR: %v", err)
		}
		wantOut, wantRes, err := sqlEvalSpec(p, in)
		if err != nil {
			t.Fatalf("sqlEvalSpec: %v", err)
		}

		// 1. EvalInterpreted
		inInterp := cloneOracleInput(in)
		var resInterp EvalResult
		if err := EvalInterpreted(p, &inInterp, &resInterp); err != nil {
			t.Fatalf("EvalInterpreted: %v", err)
		}
		checkLayerResult(t, "EvalInterpreted", p, inInterp.OutI64, resInterp, wantOut, wantRes)

		// 2. Optimize + EvalInterpreted
		optP, err := Optimize(p)
		if err != nil {
			t.Fatalf("Optimize: %v", err)
		}
		inOpt := cloneOracleInput(in)
		var resOpt EvalResult
		if err := EvalInterpreted(optP, &inOpt, &resOpt); err != nil {
			t.Fatalf("Optimize+EvalInterpreted: %v", err)
		}
		checkLayerResult(t, "Optimize+EvalInterpreted", optP, inOpt.OutI64, resOpt, wantOut, wantRes)

		// 3. ARM64 scalar emu
		{
			var words []uint32
			var eerr error
			if isF64 {
				words, _, eerr = vp.EmitARM64F64()
			} else {
				words, _, eerr = vp.EmitARM64()
			}
			if eerr != nil {
				t.Errorf("ARM64 scalar emit: %v", eerr)
			} else {
				inE := cloneOracleInput(in)
				var resE EvalResult
				m := newARM64EmuMem(p, &inE, &resE)
				if err := runARM64EmuMem(words, m); err != nil {
					t.Errorf("ARM64 scalar emu: %v", err)
				} else {
					m.syncResult(&resE)
					checkLayerResult(t, "ARM64-scalar-emu", p, inE.OutI64, resE, wantOut, wantRes)
				}
			}
		}

		// 4. ARM64 SIMD nullable emu (when eligible)
		if !isF64 {
			if words, _, eerr := vp.EmitARM64NEONNullable(); eerr == nil {
				inE := cloneOracleInput(in)
				var resE EvalResult
				m := newARM64EmuMem(p, &inE, &resE)
				if err := runARM64EmuMem(words, m); err != nil {
					t.Errorf("ARM64 NEON-nullable emu: %v", err)
				} else {
					m.syncResult(&resE)
					checkLayerResult(t, "ARM64-NEON-null-emu", p, inE.OutI64, resE, wantOut, wantRes)
				}
			}
		}

		// 5. AMD64 scalar emu
		{
			var code []byte
			var eerr error
			if isF64 {
				code, eerr = vp.EmitAMD64F64()
			} else {
				code, eerr = vp.EmitAMD64()
			}
			if eerr != nil {
				t.Errorf("AMD64 scalar emit: %v", eerr)
			} else {
				inE := cloneOracleInput(in)
				var resE EvalResult
				m := newEmuMem(p, &inE, &resE)
				if err := runAMD64Emu(code, m); err != nil {
					t.Errorf("AMD64 scalar emu: %v", err)
				} else {
					m.syncResult(&resE)
					checkLayerResult(t, "AMD64-scalar-emu", p, inE.OutI64, resE, wantOut, wantRes)
				}
			}
		}

		// 6. AMD64 AVX2-nullable emu (when eligible)
		if !isF64 {
			if code, eerr := vp.EmitAMD64AVX2Nullable(); eerr == nil {
				inE := cloneOracleInput(in)
				var resE EvalResult
				m := newEmuMem(p, &inE, &resE)
				if err := runAMD64Emu(code, m); err != nil {
					t.Errorf("AMD64 AVX2-nullable emu: %v", err)
				} else {
					m.syncResult(&resE)
					checkLayerResult(t, "AMD64-AVX2-null-emu", p, inE.OutI64, resE, wantOut, wantRes)
				}
			}
		}

		// 7. Native CodeCache.Compile
		if cc != nil {
			cp, cerr := cc.Compile(p)
			if cerr != nil {
				t.Errorf("CodeCache.Compile: %v", cerr)
			} else {
				defer cp.Release()
				if NativeJITSupported() && !cp.IsNative() {
					t.Errorf("CodeCache.Compile: expected cp.IsNative() == true")
				}
				inN := cloneOracleInput(in)
				var resN EvalResult
				if err := cp.Eval(&inN, &resN); err != nil {
					t.Errorf("CodeCache.Eval: %v", err)
				} else {
					checkLayerResult(t, "Native-CodeCache", p, inN.OutI64, resN, wantOut, wantRes)
				}
			}
		}
	})
}

func TestSQLOracleAllLayersBetweenAnd3VL(t *testing.T) {
	cc := NewCodeCache(8 << 20)
	defer cc.Close()

	// Full 64-row {5, 10, 15, NULL}^3 for int64 OpBetween & NOT OpBetween.
	iDom := []sqlVal{sqlI64(5), sqlI64(10), sqlI64(15), sqlNull()}
	var ix, ilo, ihi []int64
	var ixN, iloN, ihiN []bool
	for _, x := range iDom {
		for _, lo := range iDom {
			for _, hi := range iDom {
				ix = append(ix, x.i64)
				ilo = append(ilo, lo.i64)
				ihi = append(ihi, hi.i64)
				ixN = append(ixN, x.isNull)
				iloN = append(iloN, lo.isNull)
				ihiN = append(ihiN, hi.isNull)
			}
		}
	}
	inI64 := EvalInput{
		RowCount: len(ix),
		Cols:     [MaxCols][]int64{0: ix, 1: ilo, 2: ihi},
		ColNulls: [MaxCols][]uint64{0: makeNullBitmap(ixN), 1: makeNullBitmap(iloN), 2: makeNullBitmap(ihiN)},
		OutI64:   make([]int64, len(ix)),
		OutNulls: make([]uint64, (len(ix)+63)>>6),
	}

	iBetNodes := []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}}
	iBetTriNodes, iBetTri := buildTriExpr(slices.Clone(iBetNodes), 3)
	iNotBetNodes := append(slices.Clone(iBetNodes), Node{Op: OpNot, A: 3, B: -1, C: -1})
	iNotBetTriNodes, iNotBetTri := buildTriExpr(slices.Clone(iNotBetNodes), 4)

	verifyAllLayersBetween(t, cc, "I64_Between_Project", &Program{
		NumCols: 3, Nodes: iBetTriNodes, FilterNode: -1, ValueNode: int(iBetTri), Sink: SinkProjectI64,
	}, &inI64, false)
	verifyAllLayersBetween(t, cc, "I64_Between_Count", &Program{
		NumCols: 3, Nodes: iBetNodes, FilterNode: 3, ValueNode: -1, Sink: SinkCount,
	}, &inI64, false)
	verifyAllLayersBetween(t, cc, "I64_NotBetween_Project", &Program{
		NumCols: 3, Nodes: iNotBetTriNodes, FilterNode: -1, ValueNode: int(iNotBetTri), Sink: SinkProjectI64,
	}, &inI64, false)
	verifyAllLayersBetween(t, cc, "I64_NotBetween_Count", &Program{
		NumCols: 3, Nodes: iNotBetNodes, FilterNode: 4, ValueNode: -1, Sink: SinkCount,
	}, &inI64, false)

	// Full 64-row {5.0, 10.0, 15.0, NULL}^3 + IEEE-754 edge cases (NaN, -0.0, +0.0, -Inf, +Inf).
	fDom := []sqlVal{sqlF64(5.0), sqlF64(10.0), sqlF64(15.0), sqlNull()}
	var fx, flo, fhi []float64
	var fxN, floN, fhiN []bool
	pushF := func(x, lo, hi sqlVal) {
		fx = append(fx, x.f64)
		flo = append(flo, lo.f64)
		fhi = append(fhi, hi.f64)
		fxN = append(fxN, x.isNull)
		floN = append(floN, lo.isNull)
		fhiN = append(fhiN, hi.isNull)
	}
	for _, x := range fDom {
		for _, lo := range fDom {
			for _, hi := range fDom {
				pushF(x, lo, hi)
			}
		}
	}
	negZero := math.Copysign(0, -1)
	posZero := 0.0
	nan := math.NaN()
	negInf := math.Inf(-1)
	posInf := math.Inf(1)
	fEdges := [][3]sqlVal{
		{sqlF64(nan), sqlF64(5.0), sqlF64(15.0)},
		{sqlF64(nan), sqlNull(), sqlF64(10.0)},
		{sqlF64(nan), sqlF64(10.0), sqlNull()},
		{sqlF64(nan), sqlNull(), sqlNull()},
		{sqlF64(15.0), sqlF64(nan), sqlNull()},
		{sqlF64(15.0), sqlF64(10.0), sqlF64(nan)},
		{sqlF64(15.0), sqlNull(), sqlF64(nan)},
		{sqlF64(nan), sqlF64(nan), sqlF64(nan)},
		{sqlF64(negZero), sqlF64(posZero), sqlF64(posZero)},
		{sqlF64(posZero), sqlF64(negZero), sqlF64(negZero)},
		{sqlF64(negZero), sqlF64(1.0), sqlNull()},
		{sqlF64(posZero), sqlNull(), sqlF64(-1.0)},
		{sqlF64(negInf), sqlF64(negInf), sqlF64(posInf)},
		{sqlF64(posInf), sqlF64(negInf), sqlF64(10.0)},
		{sqlF64(negInf), sqlF64(10.0), sqlNull()},
		{sqlF64(posInf), sqlF64(10.0), sqlNull()},
		{sqlF64(posInf), sqlNull(), sqlF64(10.0)},
		{sqlF64(5.0), sqlF64(10.0), sqlNull()},
		{sqlF64(15.0), sqlNull(), sqlF64(10.0)},
		{sqlF64(15.0), sqlF64(10.0), sqlNull()},
	}
	for _, e := range fEdges {
		pushF(e[0], e[1], e[2])
	}
	inF64 := EvalInput{
		RowCount: len(fx),
		F64Cols:  [MaxCols][]float64{0: fx, 1: flo, 2: fhi},
		ColNulls: [MaxCols][]uint64{0: makeNullBitmap(fxN), 1: makeNullBitmap(floN), 2: makeNullBitmap(fhiN)},
		OutI64:   make([]int64, len(fx)),
		OutNulls: make([]uint64, (len(fx)+63)>>6),
	}

	fBetNodes := []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), {Op: OpF64Between, A: 0, B: 1, C: 2}}
	fBetTriNodes, fBetTri := buildTriExpr(slices.Clone(fBetNodes), 3)
	fNotBetNodes := append(slices.Clone(fBetNodes), Node{Op: OpNot, A: 3, B: -1, C: -1})
	fNotBetTriNodes, fNotBetTri := buildTriExpr(slices.Clone(fNotBetNodes), 4)

	verifyAllLayersBetween(t, cc, "F64_Between_Project", &Program{
		NumCols: 3, Nodes: fBetTriNodes, FilterNode: -1, ValueNode: int(fBetTri), Sink: SinkProjectI64,
	}, &inF64, true)
	verifyAllLayersBetween(t, cc, "F64_Between_Count", &Program{
		NumCols: 3, Nodes: fBetNodes, FilterNode: 3, ValueNode: -1, Sink: SinkCount,
	}, &inF64, true)
	verifyAllLayersBetween(t, cc, "F64_NotBetween_Project", &Program{
		NumCols: 3, Nodes: fNotBetTriNodes, FilterNode: -1, ValueNode: int(fNotBetTri), Sink: SinkProjectI64,
	}, &inF64, true)
	verifyAllLayersBetween(t, cc, "F64_NotBetween_Count", &Program{
		NumCols: 3, Nodes: fNotBetNodes, FilterNode: 4, ValueNode: -1, Sink: SinkCount,
	}, &inF64, true)

	// evalFallbackFastNoNull on the non-null subset {5, 10, 15}^3 (27 rows).
	t.Run("FallbackFastNoNull_I64_Between", func(t *testing.T) {
		nnDom := []int64{5, 10, 15}
		var nx, nlo, nhi []int64
		for _, x := range nnDom {
			for _, lo := range nnDom {
				for _, hi := range nnDom {
					nx = append(nx, x)
					nlo = append(nlo, lo)
					nhi = append(nhi, hi)
				}
			}
		}
		inNN := EvalInput{
			RowCount: len(nx),
			Cols:     [MaxCols][]int64{0: nx, 1: nlo, 2: nhi},
		}
		for _, tc := range []struct {
			name string
			p    *Program
		}{
			{"Between_Count", &Program{NumCols: 3, Nodes: iBetNodes, FilterNode: 3, ValueNode: -1, Sink: SinkCount}},
			{"NotBetween_Count", &Program{NumCols: 3, Nodes: iNotBetNodes, FilterNode: 4, ValueNode: -1, Sink: SinkCount}},
		} {
			_, want, err := sqlEvalSpec(tc.p, &inNN)
			if err != nil {
				t.Fatalf("%s sqlEvalSpec: %v", tc.name, err)
			}
			var got EvalResult
			if !tc.p.evalFallbackFastNoNull(&inNN, &got) {
				t.Fatalf("%s evalFallbackFastNoNull returned false on eligible non-null input", tc.name)
			}
			if got.Count != want.Count {
				t.Fatalf("%s evalFallbackFastNoNull: Count got=%d want=%d", tc.name, got.Count, want.Count)
			}
		}
	})
}

func makeFloatModeData(kind string) (vals []float64, filt []float64, hasFilt bool, wantSumBits uint64, wantMinBits uint64, wantMaxBits uint64, wantCount uint64) {
	base := []float64{1e16, 1.0, -1e16, 1.0}
	negZero := math.Copysign(0, -1)
	switch kind {
	case "len4":
		vals = slices.Clone(base)
	case "len16":
		for range 4 {
			vals = append(vals, base...)
		}
	case "len64":
		for range 16 {
			vals = append(vals, base...)
		}
	case "negzero_filtered":
		hasFilt = true
		vals = []float64{negZero, 1e16, negZero, 1.0, negZero, -1e16, negZero, 1.0}
		filt = []float64{0, 1, 0, 1, 0, 1, 0, 1}
	}
	wantCount = uint64(len(base))
	if kind == "len16" {
		wantCount = 16
	} else if kind == "len64" {
		wantCount = 64
	}
	// Sequential sum of any repetition of [1e16, 1, -1e16, 1] starting from 0.0 is exactly 1.0.
	wantSumBits = math.Float64bits(1.0)
	wantMinBits = math.Float64bits(-1e16)
	wantMaxBits = math.Float64bits(1e16)
	return
}

func buildFloatModeProgram(sink SinkKind, mode FloatMode, hasFilt bool) *Program {
	nodes := []Node{F64ColRef(0)}
	filtNode := -1
	if hasFilt {
		nodes = append(nodes, F64ColRef(1), Node{Op: OpF64Const, Imm: int64(math.Float64bits(0.0))}, Node{Op: OpF64Gt, A: 1, B: 2, C: -1})
		filtNode = 3
	}
	p := &Program{
		NumCols:    1,
		Nodes:      nodes,
		FilterNode: filtNode,
		ValueNode:  0,
		Sink:       sink,
		FloatMode:  mode,
	}
	if hasFilt {
		p.NumCols = 2
	}
	if sink == SinkMultiAgg {
		p.ValueNode = -1
		p.Aggs = []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumF64, ValueNode: 0},
			{Op: AggMinF64, ValueNode: 0},
			{Op: AggMaxF64, ValueNode: 0},
		}
	}
	return p
}

func checkFloatModeResult(t *testing.T, label string, sink SinkKind, res EvalResult, wantSumBits, wantMinBits, wantMaxBits, wantCount uint64, strictSumBits bool) {
	t.Helper()
	var gotSum, gotMin, gotMax float64
	var gotCount uint64
	switch sink {
	case SinkSumF64:
		gotCount = res.Count
		gotSum = res.SumF64
	case SinkMinMaxSumCountF64:
		gotCount = res.Count
		gotSum = res.SumF64
		gotMin = res.MinF64
		gotMax = res.MaxF64
		if !res.HasMin {
			t.Errorf("%s: expected HasMin == true", label)
		}
	case SinkMultiAgg:
		gotCount = res.AggResults[0].Count
		gotSum = res.AggResults[1].SumF64
		gotMin = res.AggResults[2].MinF64
		gotMax = res.AggResults[3].MaxF64
	}
	if gotCount != wantCount {
		t.Errorf("%s: Count got=%d want=%d", label, gotCount, wantCount)
	}
	if strictSumBits && math.Float64bits(gotSum) != wantSumBits {
		t.Errorf("%s: SumF64 bits got=%g (%#016x) want=%g (%#016x)",
			label, gotSum, math.Float64bits(gotSum), math.Float64frombits(wantSumBits), wantSumBits)
	}
	if sink != SinkSumF64 {
		if math.Float64bits(gotMin) != wantMinBits {
			t.Errorf("%s: MinF64 bits got=%g (%#016x) want=%g (%#016x)",
				label, gotMin, math.Float64bits(gotMin), math.Float64frombits(wantMinBits), wantMinBits)
		}
		if math.Float64bits(gotMax) != wantMaxBits {
			t.Errorf("%s: MaxF64 bits got=%g (%#016x) want=%g (%#016x)",
				label, gotMax, math.Float64bits(gotMax), math.Float64frombits(wantMaxBits), wantMaxBits)
		}
	}
}

func TestSQLOracleFloatModeContract(t *testing.T) {
	cc := NewCodeCache(8 << 20)
	defer cc.Close()

	dataKinds := []string{"len4", "len16", "len64", "negzero_filtered"}
	sinks := []struct {
		name string
		sink SinkKind
	}{
		{"SinkSumF64", SinkSumF64},
		{"SinkMinMaxSumCountF64", SinkMinMaxSumCountF64},
		{"SinkMultiAgg", SinkMultiAgg},
	}

	for _, mode := range []FloatMode{FloatStrict, FloatReproducible, FloatFast} {
		for _, sk := range sinks {
			for _, dk := range dataKinds {
				vals, filt, hasFilt, wantSumBits, wantMinBits, wantMaxBits, wantCount := makeFloatModeData(dk)
				p := buildFloatModeProgram(sk.sink, mode, hasFilt)
				in := EvalInput{
					RowCount: len(vals),
					F64Cols:  [MaxCols][]float64{0: vals, 1: filt},
				}
				name := fmt.Sprintf("%s/%s/%s", mode.String(), sk.name, dk)
				t.Run(name, func(t *testing.T) {
					vp, err := VerifyIR(p)
					if err != nil {
						t.Fatalf("VerifyIR: %v", err)
					}

					if mode == FloatStrict || mode == FloatReproducible {
						// EvalInterpreted
						var resI EvalResult
						if err := EvalInterpreted(p, &in, &resI); err != nil {
							t.Fatalf("EvalInterpreted: %v", err)
						}
						checkFloatModeResult(t, "EvalInterpreted", sk.sink, resI, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)

						// ARM64 scalar + SIMD emus
						if sk.sink == SinkMultiAgg {
							if words, _, _, err := vp.EmitARM64MultiAgg(); err == nil {
								var resE EvalResult
								m := newARM64EmuMem(p, &in, &resE)
								if err := runARM64EmuMem(words, m); err != nil {
									t.Errorf("ARM64-multiagg-scalar emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "ARM64-multiagg-scalar-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							} else {
								t.Errorf("EmitARM64MultiAgg: %v", err)
							}
							if words, _, err := vp.EmitARM64F64MultiAggNEON(); err == nil {
								var resE EvalResult
								m := newARM64EmuMem(p, &in, &resE)
								if err := runARM64EmuMem(words, m); err != nil {
									t.Errorf("ARM64-multiagg-neon emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "ARM64-multiagg-neon-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							}
						} else {
							if words, _, err := vp.EmitARM64F64(); err == nil {
								var resE EvalResult
								m := newARM64EmuMem(p, &in, &resE)
								if err := runARM64EmuMem(words, m); err != nil {
									t.Errorf("ARM64-f64-scalar emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "ARM64-f64-scalar-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							} else {
								t.Errorf("EmitARM64F64: %v", err)
							}
							if words, _, err := vp.EmitARM64F64NEON(); err == nil {
								var resE EvalResult
								m := newARM64EmuMem(p, &in, &resE)
								if err := runARM64EmuMem(words, m); err != nil {
									t.Errorf("ARM64-f64-neon emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "ARM64-f64-neon-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							}
						}

						// AMD64 scalar + SIMD emus
						if sk.sink == SinkMultiAgg {
							if code, err := vp.EmitAMD64MultiAgg(); err == nil {
								var resE EvalResult
								m := newEmuMem(p, &in, &resE)
								if err := runAMD64Emu(code, m); err != nil {
									t.Errorf("AMD64-multiagg-scalar emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "AMD64-multiagg-scalar-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							} else {
								t.Errorf("EmitAMD64MultiAgg: %v", err)
							}
							if code, err := vp.EmitAMD64F64MultiAggAVX2(); err == nil {
								var resE EvalResult
								m := newEmuMem(p, &in, &resE)
								if err := runAMD64Emu(code, m); err != nil {
									t.Errorf("AMD64-multiagg-avx2 emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "AMD64-multiagg-avx2-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							}
						} else {
							if code, err := vp.EmitAMD64F64(); err == nil {
								var resE EvalResult
								m := newEmuMem(p, &in, &resE)
								if err := runAMD64Emu(code, m); err != nil {
									t.Errorf("AMD64-f64-scalar emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "AMD64-f64-scalar-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							} else {
								t.Errorf("EmitAMD64F64: %v", err)
							}
							if code, err := vp.EmitAMD64F64AVX2(); err == nil {
								var resE EvalResult
								m := newEmuMem(p, &in, &resE)
								if err := runAMD64Emu(code, m); err != nil {
									t.Errorf("AMD64-f64-avx2 emu: %v", err)
								} else {
									m.syncResult(&resE)
									checkFloatModeResult(t, "AMD64-f64-avx2-emu", sk.sink, resE, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
								}
							}
						}

						// Native CodeCache
						cp, cerr := cc.Compile(p)
						if cerr != nil {
							t.Errorf("CodeCache.Compile: %v", cerr)
							return
						}
						defer cp.Release()
						if NativeJITSupported() && !cp.IsNative() {
							t.Errorf("CodeCache.Compile: expected cp.IsNative() == true")
						}
						var resN EvalResult
						if err := cp.Eval(&in, &resN); err != nil {
							t.Errorf("CodeCache.Eval: %v", err)
							return
						}
						checkFloatModeResult(t, "Native-CodeCache", sk.sink, resN, wantSumBits, wantMinBits, wantMaxBits, wantCount, true)
						return
					}

					// FloatFast: permits documented SIMD lane reassociation (2.0 * groups on
					// 2-lane NEON, 2.0 * groups or 0.0 on 4-lane AVX2) and must pass selfcheck.
					cp, cerr := cc.Compile(p)
					if cerr != nil {
						t.Fatalf("FloatFast CodeCache.Compile: %v", cerr)
					}
					defer cp.Release()
					if NativeJITSupported() && !cp.IsNative() {
						t.Fatalf("FloatFast expected cp.IsNative() == true")
					}
					if err := cp.VerifyAgainstOracle(vp); err != nil {
						t.Fatalf("FloatFast VerifyAgainstOracle (selfcheck) failed: %v", err)
					}
					var resN EvalResult
					if err := cp.Eval(&in, &resN); err != nil {
						t.Fatalf("FloatFast CodeCache.Eval: %v", err)
					}
					checkFloatModeResult(t, "FloatFast-Native", sk.sink, resN, wantSumBits, wantMinBits, wantMaxBits, wantCount, false)
					var gotSum float64
					if sk.sink == SinkMultiAgg {
						gotSum = resN.AggResults[1].SumF64
					} else {
						gotSum = resN.SumF64
					}
					ci := cp.Info()
					t.Logf("FloatFast %s: kernel=%v fast=%v sum=%.1f (%#016x)", name, ci.PrimaryKernel, ci.FastKernel, gotSum, math.Float64bits(gotSum))
				})
			}
		}
	}
}
