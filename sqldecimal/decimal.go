// Package sqldecimal provides exact arbitrary-precision PostgreSQL-compatible
// SQL decimal arithmetic, positional number formatting, numeric text
// normalization, and overflow-checked int64/float64 parsing kernels.
//
// Warm operations on a retained Decimal workspace and caller-owned output
// slice execute with 0 B/op and 0 allocs/op once internal math/big buffers
// reach their high-water mark.
package sqldecimal

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"strconv"
	"sync/atomic"
)

// Sentinel errors returned by exact decimal arithmetic and numeric helpers.
var (
	ErrDivisionByZero = errors.New("sqldecimal: division by zero")
	ErrNumericRange   = errors.New("sqldecimal: numeric range exceeded")
	ErrBudgetExceeded = errors.New("sqldecimal: exact decimal budget exceeded")
)

// DivisionByZeroError is the exact runtime error for / and % with a numeric
// zero divisor. Pos is the UTF-8 source byte position of the authored operator.
type DivisionByZeroError struct{ Pos int }

func (e *DivisionByZeroError) Error() string {
	return fmt.Sprintf("sqldecimal: division or modulo by zero at byte %d: %v", e.Pos, ErrDivisionByZero)
}
func (e *DivisionByZeroError) Unwrap() error { return ErrDivisionByZero }
func (e *DivisionByZeroError) Position() int { return e.Pos }

// NumericRangeError reports an exact decimal operation whose required
// coefficient/exponent workspace cannot be represented or admitted under the
// execution's exact-decimal budget. It never substitutes float64 or infinity.
type NumericRangeError struct {
	Pos       int
	Operation string
	Requested int64
	Limit     int64
}

func (e *NumericRangeError) Error() string {
	return fmt.Sprintf(
		"sqldecimal: %s at byte %d needs %d exact-decimal bytes with limit %d: %v",
		e.Operation, e.Pos, e.Requested, e.Limit, ErrNumericRange,
	)
}
func (e *NumericRangeError) Unwrap() error { return ErrNumericRange }
func (e *NumericRangeError) Position() int { return e.Pos }

// BudgetLimitError reports a bounded exact-decimal reservation failure.
type BudgetLimitError struct {
	Limit     int64
	Used      int64
	Requested int64
}

func (e *BudgetLimitError) Error() string {
	return fmt.Sprintf(
		"sqldecimal: exact decimal needs %d additional bytes with %d of %d already retained: %v",
		e.Requested, e.Used, e.Limit, ErrBudgetExceeded,
	)
}
func (e *BudgetLimitError) Unwrap() error { return ErrBudgetExceeded }

// BudgetError positions a BudgetLimitError at the scalar operator that
// requested the storage. It unwraps to ErrBudgetExceeded (never ErrNumericRange).
type BudgetError struct {
	Pos       int
	Operation string
	Err       error
}

func (e *BudgetError) Error() string {
	if e == nil {
		return ErrBudgetExceeded.Error()
	}
	return fmt.Sprintf("sqldecimal: %s at byte %d: %v", e.Operation, e.Pos, e.Err)
}

func (e *BudgetError) Unwrap() error {
	if e == nil {
		return ErrBudgetExceeded
	}
	return e.Err
}

func (e *BudgetError) Position() int {
	if e == nil {
		return 0
	}
	return e.Pos
}

// Budget tracks the total retained exact-decimal workspace bytes permitted for
// a single statement execution. A nil *Budget disables budget enforcement.
type Budget struct {
	limit int64
	epoch uint64
	used  atomic.Int64
	// OnCharge is an optional callback invoked with the new total retained
	// bytes whenever a lease grows. If it returns an error, the reservation
	// is rolled back and the error is returned.
	OnCharge func(totalBytes int64) error
}

// Begin resets the budget for a new execution with the given byte limit.
func (b *Budget) Begin(limit int64) {
	b.limit = limit
	b.epoch++
	if b.epoch == 0 {
		b.epoch = 1
	}
	b.used.Store(0)
}

// Limit returns the currently configured byte limit.
func (b *Budget) Limit() int64 { return b.limit }

// Used returns the bytes currently reserved in the active epoch.
func (b *Budget) Used() int64 { return b.used.Load() }

// Lease retains a single workspace's high-water reservation against a Budget.
type Lease struct {
	epoch    uint64
	reserved int64
}

func (l *Lease) reserve(b *Budget, need int64) error {
	if need < 0 {
		return &BudgetLimitError{
			Limit: b.limit, Used: b.used.Load(), Requested: math.MaxInt64,
		}
	}
	if l.epoch != b.epoch {
		l.epoch = b.epoch
		l.reserved = 0
	}
	if need <= l.reserved {
		return nil
	}
	delta := need - l.reserved
	for {
		used := b.used.Load()
		if delta > b.limit-used {
			return &BudgetLimitError{
				Limit: b.limit, Used: used, Requested: delta,
			}
		}
		if b.used.CompareAndSwap(used, used+delta) {
			if b.OnCharge != nil {
				if err := b.OnCharge(used + delta); err != nil {
					b.used.Add(-delta)
					return err
				}
			}
			l.reserved = need
			return nil
		}
	}
}

// Op selects a binary exact decimal operation.
type Op uint8

const (
	OpAdd Op = iota
	OpSubtract
	OpMultiply
	OpDivide
	OpModulo
	OpIntegerDivide
)

// String returns the canonical operation name used in diagnostics.
func (o Op) String() string {
	switch o {
	case OpAdd:
		return "addition"
	case OpSubtract:
		return "subtraction"
	case OpMultiply:
		return "multiplication"
	case OpDivide, OpIntegerDivide:
		return "division"
	default:
		return "modulo"
	}
}

// BaseWorkspaceBytes is the fixed per-operation reservation floor.
const BaseWorkspaceBytes = int64(768)

// PostgreSQL numeric division constants (src/backend/utils/adt/numeric.c).
const (
	numericMinSigDigits    = 16
	numericMaxDisplayScale = 1000
	numericDecDigits       = 4
)

var (
	bigTen         = big.NewInt(10)
	bigOne         = big.NewInt(1)
	bigDecimalBase = big.NewInt(1_000_000_000_000_000_000)
	bigPow10       [65]big.Int
)

func init() {
	bigPow10[0].SetInt64(1)
	for i := 1; i < len(bigPow10); i++ {
		bigPow10[i].Mul(&bigPow10[i-1], bigTen)
	}
}

// Decimal holds reusable math/big receivers and scratch buffers for exact
// arbitrary-precision SQL decimal operations. A warmed Decimal whose operand
// magnitudes remain within its high-water mark performs 0 heap allocations.
type Decimal struct {
	a, b       big.Int
	left       big.Int
	right      big.Int
	result     big.Int
	den        big.Int
	rem        big.Int
	aux        big.Int
	tmp        big.Int
	pow        big.Int
	chunk      big.Int
	digits     []byte
	parse      []byte
	chunks     []uint64
	lease      Lease
	leftScale  int64
	rightScale int64
}

// Binary executes op on exact JSON number spellings left and right, appending
// the canonical exponent-form result into dst and returning the updated slice
// and starting byte offset of the appended spelling.
//
// PostgreSQL display scale semantics are preserved: +, -, and % keep the
// larger operand display scale, * keeps the sum of both, and / chooses scale
// via PostgreSQL's select_div_scale (base-10000 weight, rounded half away from
// zero).
func (d *Decimal) Binary(
	op Op,
	left, right []byte,
	pos int,
	dst []byte,
	budget *Budget,
) ([]byte, int, error) {
	need := BaseWorkspaceBytes + 12*int64(len(left)+len(right)+64)
	if err := d.Reserve(need, pos, op.String(), budget); err != nil {
		return dst, 0, err
	}
	var err error
	d.leftScale, err = d.parseNumber(&d.a, left)
	if err != nil {
		return dst, 0, d.rangeError(pos, op.String(), math.MaxInt64, budget)
	}
	d.rightScale, err = d.parseNumber(&d.b, right)
	if err != nil {
		return dst, 0, d.rangeError(pos, op.String(), math.MaxInt64, budget)
	}

	if (op == OpDivide || op == OpModulo || op == OpIntegerDivide) && d.b.Sign() == 0 {
		return dst, 0, &DivisionByZeroError{Pos: pos}
	}
	var scale int64
	switch op {
	case OpAdd, OpSubtract:
		scale, err = d.addSub(op == OpSubtract, pos, budget)
	case OpMultiply:
		scale, err = d.multiply(pos, budget)
	case OpDivide:
		scale, err = d.divide(pos, budget)
	case OpModulo:
		scale, err = d.modulo(pos, budget)
	case OpIntegerDivide:
		scale, err = d.integerDivide(pos, budget)
	default:
		err = fmt.Errorf("sqldecimal: invalid arithmetic operation %d", op)
	}
	if err != nil {
		return dst, 0, err
	}
	var dscale int64
	switch op {
	case OpAdd, OpSubtract, OpModulo:
		dscale = max(-min(d.leftScale, 0), -min(d.rightScale, 0))
	case OpMultiply:
		dscale, err = checkedScale(-min(d.leftScale, 0), -min(d.rightScale, 0))
		if err != nil {
			return dst, 0, d.rangeError(pos, op.String(), math.MaxInt64, budget)
		}
	}
	if scale > -dscale {
		shift := scale + dscale
		if err := d.Reserve(BaseWorkspaceBytes+8*(digitsUpper(&d.result)+shift+64), pos, op.String(), budget); err != nil {
			return dst, 0, err
		}
		if err := d.mulPow10(&d.result, shift); err != nil {
			return dst, 0, d.rangeError(pos, op.String(), math.MaxInt64, budget)
		}
		scale = -dscale
	}
	start := len(dst)
	dst, err = d.AppendNumber(dst, &d.result, scale, pos, op.String(), budget)
	if err != nil {
		return dst[:start], 0, err
	}
	return dst, start, nil
}

// Reserve checks and records a workspace byte reservation against budget.
// A negative need is reported as NumericRangeError (never as BudgetError).
func (d *Decimal) Reserve(need int64, pos int, operation string, budget *Budget) error {
	if need < 0 {
		return d.rangeError(pos, operation, math.MaxInt64, budget)
	}
	if budget == nil {
		return nil
	}
	if err := d.lease.reserve(budget, need); err != nil {
		return &BudgetError{
			Pos: pos, Operation: operation, Err: err,
		}
	}
	return nil
}

// RoundToInt64 rounds an exact JSON number spelling to the nearest int64,
// ties away from zero (PostgreSQL numeric) when halfEven is false or ties to
// even (IEEE float) when halfEven is true. Returns ok=false outside int64.
func (d *Decimal) RoundToInt64(raw []byte, halfEven bool) (int64, bool) {
	if v, ok := ParseExactInt64JSON(raw); ok {
		return v, true
	}
	parsed := parseDecimalSummary(raw)
	if parsed.zero {
		return 0, true
	}
	if parsed.weightWide || parsed.weightCompact > 18 {
		return 0, false
	}
	if parsed.weightCompact < -1 {
		return 0, true
	}
	scale, err := d.parseNumber(&d.a, raw)
	if err != nil || scale >= 0 {
		return 0, false
	}
	if -scale > math.MaxInt32 {
		return 0, true
	}
	d.den.SetInt64(1)
	if err := d.mulPow10(&d.den, -scale); err != nil {
		return 0, false
	}
	neg := d.a.Sign() < 0
	d.left.Abs(&d.a)
	d.result.QuoRem(&d.left, &d.den, &d.rem)
	d.aux.Lsh(&d.rem, 1)
	cmp := d.aux.Cmp(&d.den)
	if cmp > 0 || cmp == 0 && (!halfEven || d.result.Bit(0) != 0) {
		d.result.Add(&d.result, bigOne)
	}
	if neg {
		d.result.Neg(&d.result)
	}
	if !d.result.IsInt64() {
		return 0, false
	}
	return d.result.Int64(), true
}

// RoundNumberToInt64 is PostgreSQL's numeric-to-integer assignment cast over
// an exact JSON number: integer values are exact, fractions round half away
// from zero. Returns ok=false outside int64.
func RoundNumberToInt64(raw []byte) (int64, bool) {
	if v, ok := ParseExactInt64JSON(raw); ok {
		return v, true
	}
	var d Decimal
	return d.RoundToInt64(raw, false)
}

// AppendNumber formats coefficient × 10^scale in canonical exponent form,
// preserving display scale on zero (e.g. 0.00 for scale=-2).
func (d *Decimal) AppendNumber(
	dst []byte,
	coefficient *big.Int,
	scale int64,
	pos int,
	operation string,
	budget *Budget,
) ([]byte, error) {
	if coefficient.Sign() == 0 {
		dst = append(dst, '0')
		if scale < 0 && scale >= -numericMaxDisplayScale-1 {
			dst = append(dst, '.')
			for i := int64(0); i < -scale; i++ {
				dst = append(dst, '0')
			}
		}
		return dst, nil
	}
	d.digits = d.appendBigDecimal(d.digits[:0], coefficient)
	negative := d.digits[0] == '-'
	magnitude := d.digits
	if negative {
		magnitude = magnitude[1:]
	}
	exponent, ok := CheckedAddInt64(scale, int64(len(magnitude)-1))
	if !ok {
		return dst, d.rangeError(pos, operation, math.MaxInt64, budget)
	}
	if negative {
		dst = append(dst, '-')
	}
	dst = append(dst, magnitude[0])
	if len(magnitude) > 1 {
		dst = append(dst, '.')
		dst = append(dst, magnitude[1:]...)
	}
	if exponent != 0 {
		dst = append(dst, 'e')
		dst = strconv.AppendInt(dst, exponent, 10)
	}
	return dst, nil
}

func (d *Decimal) parseNumber(dst *big.Int, raw []byte) (int64, error) {
	i := 0
	neg := i < len(raw) && raw[i] == '-'
	if neg {
		i++
	}
	d.parse = d.parse[:0]
	for i < len(raw) && raw[i] >= '0' && raw[i] <= '9' {
		d.parse = append(d.parse, raw[i])
		i++
	}
	frac := int64(0)
	if i < len(raw) && raw[i] == '.' {
		i++
		for i < len(raw) && raw[i] >= '0' && raw[i] <= '9' {
			d.parse = append(d.parse, raw[i])
			frac++
			i++
		}
	}
	if len(d.parse) == 0 {
		return 0, ErrNumericRange
	}
	lead := 0
	for lead < len(d.parse)-1 && d.parse[lead] == '0' {
		lead++
	}
	digits := d.parse[lead:]
	zero := len(digits) == 1 && digits[0] == '0'
	var exp int64
	if i < len(raw) && (raw[i] == 'e' || raw[i] == 'E') {
		i++
		expNeg := false
		if i < len(raw) && (raw[i] == '+' || raw[i] == '-') {
			expNeg = raw[i] == '-'
			i++
		}
		for i < len(raw) && raw[i] == '0' {
			i++
		}
		if len(raw)-i > 18 {
			if zero && !expNeg {
				dst.SetInt64(0)
				return 0, nil
			}
			return 0, ErrNumericRange
		}
		for ; i < len(raw); i++ {
			exp = exp*10 + int64(raw[i]-'0')
		}
		if expNeg {
			exp = -exp
		}
	}
	if zero {
		dst.SetInt64(0)
	} else {
		d.parseBigDigits(dst, digits)
		if neg {
			dst.Neg(dst)
		}
	}
	return checkedScale(exp, -frac)
}

func (d *Decimal) parseBigDigits(dst *big.Int, digits []byte) {
	first := true
	for len(digits) != 0 {
		width := min(len(digits), 18)
		var value uint64
		base := uint64(1)
		for _, digit := range digits[:width] {
			value = value*10 + uint64(digit-'0')
			base *= 10
		}
		if first {
			dst.SetUint64(value)
			first = false
		} else {
			d.chunk.SetUint64(base)
			dst.Mul(dst, &d.chunk)
			d.chunk.SetUint64(value)
			dst.Add(dst, &d.chunk)
		}
		digits = digits[width:]
	}
}

func checkedScale(a, b int64) (int64, error) {
	value, ok := CheckedAddInt64(a, b)
	if !ok {
		return 0, ErrNumericRange
	}
	return value, nil
}

func (d *Decimal) alignOperands(pos int, op string, budget *Budget) (int64, error) {
	scale := min(d.leftScale, d.rightScale)
	leftShift, rightShift := d.leftScale-scale, d.rightScale-scale
	need, ok := alignedNeed(&d.a, &d.b, leftShift, rightShift)
	if !ok {
		return 0, d.rangeError(pos, op, math.MaxInt64, budget)
	}
	if err := d.Reserve(need, pos, op, budget); err != nil {
		return 0, err
	}
	d.left.Set(&d.a)
	d.right.Set(&d.b)
	if err := d.mulPow10(&d.left, leftShift); err != nil {
		return 0, d.rangeError(pos, op, need, budget)
	}
	if err := d.mulPow10(&d.right, rightShift); err != nil {
		return 0, d.rangeError(pos, op, need, budget)
	}
	return scale, nil
}

func (d *Decimal) addSub(subtract bool, pos int, budget *Budget) (int64, error) {
	scale, err := d.alignOperands(pos, "addition", budget)
	if err != nil {
		return 0, err
	}
	if subtract {
		d.result.Sub(&d.left, &d.right)
	} else {
		d.result.Add(&d.left, &d.right)
	}
	return scale, nil
}

func alignedNeed(a, b *big.Int, leftShift, rightShift int64) (int64, bool) {
	if leftShift < 0 || rightShift < 0 || leftShift > math.MaxInt32 || rightShift > math.MaxInt32 {
		return 0, false
	}
	digits := digitsUpper(a) + digitsUpper(b)
	if digits > math.MaxInt64-leftShift-rightShift-256 {
		return 0, false
	}
	return BaseWorkspaceBytes + 8*(digits+leftShift+rightShift+256), true
}

func digitsUpper(value *big.Int) int64 {
	bits := int64(value.BitLen())
	if bits == 0 {
		return 1
	}
	return (bits*1233)/4096 + 1
}

func (d *Decimal) multiply(pos int, budget *Budget) (int64, error) {
	scale, err := checkedScale(d.leftScale, d.rightScale)
	if err != nil {
		return 0, d.rangeError(pos, "multiplication", math.MaxInt64, budget)
	}
	need := BaseWorkspaceBytes + 8*int64((d.a.BitLen()+d.b.BitLen())/3+256)
	if err := d.Reserve(need, pos, "multiplication", budget); err != nil {
		return 0, err
	}
	d.result.Mul(&d.a, &d.b)
	return scale, nil
}

func (d *Decimal) modulo(pos int, budget *Budget) (int64, error) {
	scale, err := d.alignOperands(pos, "modulo", budget)
	if err != nil {
		return 0, err
	}
	d.result.Rem(&d.left, &d.right)
	return scale, nil
}

func (d *Decimal) integerDivide(pos int, budget *Budget) (int64, error) {
	if _, err := d.alignOperands(pos, "division", budget); err != nil {
		return 0, err
	}
	d.result.QuoRem(&d.left, &d.right, &d.rem)
	return 0, nil
}

func (d *Decimal) divide(pos int, budget *Budget) (int64, error) {
	rscale := d.selectDivScale()
	k, err := checkedScale(d.leftScale, -d.rightScale)
	if err == nil {
		k, err = checkedScale(k, rscale)
	}
	if err != nil || k > math.MaxInt32 || k < -math.MaxInt32 {
		return 0, d.rangeError(pos, "division", math.MaxInt64, budget)
	}
	need := BaseWorkspaceBytes + 8*(digitsUpper(&d.a)+digitsUpper(&d.b)+int64(AbsInt64(k))+256)
	if err := d.Reserve(need, pos, "division", budget); err != nil {
		return 0, err
	}
	sign := d.a.Sign() * d.b.Sign()
	d.left.Abs(&d.a)
	d.den.Abs(&d.b)
	if k >= 0 {
		if err := d.mulPow10(&d.left, k); err != nil {
			return 0, d.rangeError(pos, "division", need, budget)
		}
	} else if err := d.mulPow10(&d.den, -k); err != nil {
		return 0, d.rangeError(pos, "division", need, budget)
	}
	d.result.QuoRem(&d.left, &d.den, &d.rem)
	d.aux.Lsh(&d.rem, 1)
	if d.aux.Cmp(&d.den) >= 0 {
		d.result.Add(&d.result, bigOne)
	}
	if sign < 0 {
		d.result.Neg(&d.result)
	}
	return -rscale, nil
}

func (d *Decimal) selectDivScale() int64 {
	weight1, first1 := d.nbaseLead(&d.a, d.leftScale)
	weight2, first2 := d.nbaseLead(&d.b, d.rightScale)
	qweight := weight1 - weight2
	if first1 <= first2 {
		qweight--
	}
	rscale := numericMinSigDigits - qweight*numericDecDigits
	rscale = max(rscale, -min(d.leftScale, 0), -min(d.rightScale, 0), 0)
	return min(rscale, numericMaxDisplayScale)
}

func (d *Decimal) nbaseLead(v *big.Int, scale int64) (int64, int64) {
	if v.Sign() == 0 {
		return 0, 0
	}
	d.digits = d.appendBigDecimal(d.digits[:0], v)
	mag := d.digits
	if mag[0] == '-' {
		mag = mag[1:]
	}
	e := scale + int64(len(mag)) - 1
	weight := e / numericDecDigits
	if e < 0 && e%numericDecDigits != 0 {
		weight--
	}
	width := e - weight*numericDecDigits + 1
	var first int64
	for i := int64(0); i < width; i++ {
		first *= 10
		if i < int64(len(mag)) {
			first += int64(mag[i] - '0')
		}
	}
	return weight, first
}

func (d *Decimal) splitBigDecimal(value *big.Int) []uint64 {
	d.chunks = d.chunks[:0]
	d.tmp.Abs(value)
	for d.tmp.Sign() != 0 {
		d.tmp.QuoRem(&d.tmp, bigDecimalBase, &d.rem)
		d.chunks = append(d.chunks, d.rem.Uint64())
	}
	return d.chunks
}

func (d *Decimal) mulPow10(value *big.Int, shift int64) error {
	if shift < 0 || shift > math.MaxInt32 {
		return ErrNumericRange
	}
	if shift == 0 || value.Sign() == 0 {
		return nil
	}
	for shift > 0 {
		step := min(shift, int64(len(bigPow10)-1))
		d.pow.Mul(value, &bigPow10[step])
		value.Set(&d.pow)
		shift -= step
	}
	return nil
}

func (d *Decimal) appendBigDecimal(dst []byte, value *big.Int) []byte {
	negative := value.Sign() < 0
	chunks := d.splitBigDecimal(value)
	if negative {
		dst = append(dst, '-')
	}
	if len(chunks) == 0 {
		return append(dst, '0')
	}
	dst = strconv.AppendUint(dst, chunks[len(chunks)-1], 10)
	for index := len(chunks) - 2; index >= 0; index-- {
		v := chunks[index]
		start := len(dst)
		dst = append(dst, "000000000000000000"...)
		for pos := start + 17; pos >= start; pos-- {
			dst[pos] = byte(v%10) + '0'
			v /= 10
		}
	}
	return dst
}

func (d *Decimal) rangeError(pos int, operation string, requested int64, budget *Budget) error {
	limit := int64(0)
	if budget != nil {
		limit = budget.limit
	}
	return &NumericRangeError{
		Pos: pos, Operation: operation, Requested: requested, Limit: limit,
	}
}
