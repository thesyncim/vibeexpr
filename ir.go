package exprjit

import (
	"encoding/binary"
	"errors"
	"math"

	"github.com/cespare/xxhash/v2"
)

const (
	// MaxOps bounds the number of SSA nodes in one expression DAG.
	MaxOps = 128
	// spillScratchSlots reserves dedicated scratch slots beyond SSA node indices
	// MaxOps..MaxOps+spillScratchSlots-1 so emitters never alias live node spills.
	spillScratchSlots = 16
	// MaxCols bounds the number of input int64/float64 columns referenced by a program.
	MaxCols = 32
	// MaxBitsets bounds the number of multi-bitmap slots probed by OpBitsetSlot.
	MaxBitsets = 8
	// MaxProbeTables bounds the number of multi-table hash-join probe slots.
	MaxProbeTables = 4
	// MaxBlooms bounds the number of blocked Bloom filter slots for OpBloomProbe.
	MaxBlooms = 4
	// MaxStrViewCols bounds the number of composable German-style string column
	// and target slots referenced by OpStrView16Cmp inside Program.
	MaxStrViewCols = 8
	// MaxStrProbeTables bounds the number of read-only string hash-set slots
	// referenced by OpStrViewHashProbe inside Program.
	MaxStrProbeTables = 4
	// MaxParams bounds the number of runtime scalar parameter slots per program.
	MaxParams = 16
	// MaxAggs bounds the number of fused aggregates in a SinkMultiAgg program.
	MaxAggs = 16
	// MaxGroups bounds the cardinality of SinkGroupCodeSum hash-free code tables.
	MaxGroups = 65536
	// MorselRows is the chunk size executed per native entry so Go safepoints
	// and async preemption remain responsive.
	MorselRows = 16384

	// DefaultCodeCacheBytes bounds total executable pages retained by a CodeCache (4 MiB).
	DefaultCodeCacheBytes = 4 << 20
)

var (
	// ErrInvalidIR reports a malformed, non-DAG, ill-typed, or out-of-bounds IR program.
	ErrInvalidIR = errors.New("exprjit: invalid expression IR")
	// ErrVerifyRejected reports machine code rejected by the static instruction verifier.
	ErrVerifyRejected = errors.New("exprjit: native code rejected by static verifier")
	// ErrBounds reports input/output slice lengths smaller than required for execution.
	ErrBounds = errors.New("exprjit: buffer bounds check failed")
	// ErrUnsupported reports a platform, build tag, or runtime without executable mmap.
	ErrUnsupported = errors.New("exprjit: native JIT unavailable")
	// ErrCacheClosed reports use of a closed CodeCache.
	ErrCacheClosed = errors.New("exprjit: code cache is closed")
)

// FloatMode specifies floating-point reduction semantics for float64 sums.
type FloatMode uint8

const (
	// FloatStrict (default) preserves sequential interpreter evaluation order,
	// requiring exact IEEE-754 bit-for-bit parity on non-NaN results.
	FloatStrict FloatMode = iota
	// FloatFast permits documented SIMD lane reassociation for float64 sums.
	FloatFast
	// FloatReproducible enforces deterministic cross-architecture reduction
	// (sequential IEEE-754 order across ARM64, AMD64, and portable backends).
	FloatReproducible
)

// String returns a concise name for m.
func (m FloatMode) String() string {
	switch m {
	case FloatStrict:
		return "strict"
	case FloatFast:
		return "fast"
	case FloatReproducible:
		return "reproducible"
	default:
		return "invalid"
	}
}

// ValueType is the static type of an SSA node in a Program.
type ValueType uint8

const (
	TypeInvalid ValueType = iota
	TypeInt64
	TypeBool
	TypeFloat64
)

// Op identifies one pure scalar DAG opcode.
type Op uint8

const (
	OpInvalid Op = iota
	OpColRef
	OpConstI64
	OpAdd
	OpSub
	OpMul
	OpBitAnd
	OpBitOr
	OpBitXor
	OpShl
	OpShr
	OpNeg
	OpAbs
	OpEq
	OpNe
	OpLt
	OpLe
	OpGt
	OpGe
	OpBetween
	OpAnd
	OpOr
	OpNot
	OpSelect   // branchless CASE WHEN A THEN B ELSE C END
	OpCoalesce // returns A if non-null, else B
	OpIsNull
	OpIsNotNull
	OpMin2
	OpMax2
	OpDivConst     // Granlund-Montgomery signed magic division by Imm (Imm != 0)
	OpModConst     // x - (x / Imm) * Imm using signed magic division (Imm != 0)
	OpInBitset64   // branchless uint64(A - Imm) < 64 && ((Mask >> uint64(A - Imm)) & 1) != 0
	OpBitsetLookup // bounds-checked semi-join bitmap probe on EvalInput.Bitset
	OpF64ColRef
	OpF64Const
	OpF64Add
	OpF64Sub
	OpF64Mul
	OpF64Div
	OpF64Neg
	OpF64Abs
	OpF64Eq
	OpF64Ne
	OpF64Lt
	OpF64Le
	OpF64Gt
	OpF64Ge
	OpI64ToF64
	OpPrefixEq            // 8-byte big-endian prefix equality: uint64(A) == uint64(B)
	OpPrefixLt            // 8-byte big-endian prefix unsigned less-than: uint64(A) < uint64(B)
	OpHashMix64           // SplitMix64 bijective 64-bit hash mix
	OpNullIf              // NULLIF(A, B): NULL if both non-null and A == B, else A
	OpIsDistinctFrom      // A IS DISTINCT FROM B (NULL-safe, always non-null bool)
	OpF64Between          // float64 (A >= B) AND (A <= C) (IEEE-754 ordered, exact SQL 3VL)
	OpF64Min2             // float64 min(A, B): if A <= B { A } else { B }
	OpF64Max2             // float64 max(A, B): if A >= B { A } else { B }
	OpF64Sqrt             // float64 hardware sqrt(A) (IEEE-754)
	OpF64Select           // branchless float64 CASE WHEN A THEN B ELSE C END
	OpF64Coalesce         // float64 COALESCE(A, B)
	OpF64IsNull           // float64 A IS NULL (always non-null bool)
	OpF64IsNotNull        // float64 A IS NOT NULL (always non-null bool)
	OpF64ToI64Trunc       // float64 -> int64 NaN/Inf/overflow-safe truncation
	OpBitsetSlot          // bounds-checked multi-bitmap probe on EvalInput.Bitsets[Imm] (Imm in 0..7)
	OpParamI64            // runtime int64 scalar parameter EvalInput.ParamsI64[Imm] (Imm in 0..7)
	OpParamF64            // runtime float64 scalar parameter EvalInput.ParamsF64[Imm] (Imm in 0..15)
	OpColRefBitPacked     // zero-decompression unsigned bit-packed column (Mask in {2,4,8,16,32})
	OpColRefZigZagW       // zero-decompression zigzag-encoded packed column (Mask in {2,4,8,16,32})
	OpColRefFOR           // zero-decompression frame-of-reference packed column (Mask in {2,4,8,16,32}, Imm=base)
	OpHashProbeExists     // read-only open-addressed semi-join hash probe returning bool
	OpHashProbeI64        // read-only open-addressed hash-join lookup returning int64 or SQL NULL
	OpHashProbeSlotExists // read-only multi-slot hash-join membership probe (Imm in 0..3)
	OpHashProbeSlotI64    // read-only multi-slot hash-join payload lookup (Imm in 0..3)
	OpBloomProbe          // cache-line blocked 8-word Bloom filter probe (Imm in 0..3)
	OpColRefALP           // zero-decompression ALP float64 column (Mask=width, Imm=FOR base)
	OpColRefFSSTEq        // zero-decompression FSST exact string match (Col=slot, Imm=pattern slot)
	OpColRefFSSTPrefix    // zero-decompression FSST prefix match (Col=slot, Imm=pattern slot)
	OpJSONBGetI64         // native binary JSONB field extract as int64 (Col=doc slot, Imm=key slot)
	OpJSONBGetF64         // native binary JSONB field extract as float64 (Col=doc slot, Imm=key slot)
	OpJSONBHasKey         // native binary JSONB key existence check -> bool (Col=doc slot, Imm=key slot)
	OpJSONBTypeOf         // native binary JSONB value kind -> int64 0..6 (Col=doc slot, Imm=key slot)
	OpJSONBGetBool        // native binary JSONB bool extract -> int64 0/1 (Col=doc slot, Imm=key slot)
	OpJSONBStrEq          // native binary JSONB string equality -> bool (Col=doc slot, Imm=key slot, Mask=target slot)
	OpJSONBStrPrefix      // native binary JSONB string prefix -> bool (Col=doc slot, Imm=key slot, Mask=target slot)
	OpColRefRLE           // run-length encoded int64 column (Col=rle slot)
	OpColRefByteSlice     // vertical MSB-first 64-bit ByteSlice column (Col=byteslice slot)
	OpStrView16Cmp        // composable 16-byte German-style string comparison (Col=col slot, Mask=StrView16Op, Imm=target slot)
	OpStrViewHashProbe    // composable read-only string hash-set membership probe (Col=strview col slot, Imm=probe table slot)
	opMax
)

// SinkKind selects how evaluated rows are reduced or materialized.
type SinkKind uint8

const (
	SinkInvalid SinkKind = iota
	SinkCount
	SinkSumI64
	SinkMinMaxSumCount
	SinkFilterIndices
	SinkGroupCodeSum
	SinkGroupMinMaxSumCount
	SinkSumF64
	SinkMinMaxSumCountF64
	SinkGroupCodeSumF64
	SinkHashGroupSum            // arbitrary-cardinality power-of-2 open-addressed hash table
	SinkProjectI64              // materialize int64 ValueNode into OutI64 + optional OutNulls
	SinkProjectF64              // materialize float64 ValueNode into OutF64 + optional OutNulls
	SinkFilterBitmask           // materialize passing FilterNode rows into packed OutBitmask
	SinkTopKF64                 // inline min-heap keeping top-K highest float64 scores (ties: lowest row index)
	SinkHashGroupMinMaxSumCount // power-of-2 open-addressed hash table tracking min/max/sum/count per key
	SinkMultiAgg                // fused single-pass multi-aggregate evaluation over Program.Aggs
	SinkHashGroupMultiAgg       // 1-col or 2-col hash GROUP BY with 1..MaxAggs mixed I64/F64 aggs
	SinkGroupMultiAgg           // direct-indexed dense 0..MaxGroups-1 GROUP BY with 1..MaxAggs mixed I64/F64 aggs
	SinkTopKI64                 // inline min/max-heap keeping top-K int64 scores (ties: lowest row index)
	SinkRadixPartition          // scatter (GroupCol key, ValueNode val) into 2^RadixBits partitions
	sinkMax
)

// NullRule classifies an opcode's SQL 3-valued NULL propagation behavior.
type NullRule uint8

const (
	// NullStrict propagates NULL if any operand is NULL.
	NullStrict NullRule = iota
	// NullNever always produces a non-NULL result (e.g. constants, IS NULL, IS DISTINCT FROM).
	NullNever
	// NullSpecial implements non-strict 3VL rules (AND, OR, SELECT, COALESCE, NULLIF).
	NullSpecial
)

// OpMeta is the single source of truth describing one SSA opcode.
// Consulted by verify.go, opt.go, doc checks, and TestAllBackendsCoverAllOpsAndSinks.
type OpMeta struct {
	Name         string
	Arity        uint8
	ArgTypes     [3]ValueType // TypeInvalid means polymorphic (checked by VerifyIR)
	RetType      ValueType    // TypeInvalid means polymorphic (inherits operand type)
	Pure         bool
	Commutative  bool
	NullRule     NullRule
	SIMDEligible bool
	FPEligible   bool
}

// SinkMeta is the single source of truth describing one SinkKind.
type SinkMeta struct {
	Name       string
	NeedsValue bool
	ValueType  ValueType // TypeInvalid if ValueNode must be -1
	NeedsGroup bool
	NeedsF64   bool
}

var opMeta = [opMax]OpMeta{
	OpColRef:              {Name: "ColRef", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial, SIMDEligible: true},
	OpConstI64:            {Name: "ConstI64", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullNever, SIMDEligible: true},
	OpAdd:                 {Name: "Add", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true},
	OpSub:                 {Name: "Sub", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict, SIMDEligible: true},
	OpMul:                 {Name: "Mul", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, Commutative: true, NullRule: NullStrict},
	OpBitAnd:              {Name: "BitAnd", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true},
	OpBitOr:               {Name: "BitOr", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true},
	OpBitXor:              {Name: "BitXor", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true},
	OpShl:                 {Name: "Shl", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpShr:                 {Name: "Shr", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpNeg:                 {Name: "Neg", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpAbs:                 {Name: "Abs", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpEq:                  {Name: "Eq", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true},
	OpNe:                  {Name: "Ne", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true},
	OpLt:                  {Name: "Lt", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true},
	OpLe:                  {Name: "Le", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true},
	OpGt:                  {Name: "Gt", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true},
	OpGe:                  {Name: "Ge", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true},
	OpBetween:             {Name: "Between", Arity: 3, ArgTypes: [3]ValueType{TypeInt64, TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullSpecial, SIMDEligible: true},
	OpAnd:                 {Name: "And", Arity: 2, ArgTypes: [3]ValueType{TypeBool, TypeBool}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullSpecial, SIMDEligible: true},
	OpOr:                  {Name: "Or", Arity: 2, ArgTypes: [3]ValueType{TypeBool, TypeBool}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullSpecial, SIMDEligible: true},
	OpNot:                 {Name: "Not", Arity: 1, ArgTypes: [3]ValueType{TypeBool}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true},
	OpSelect:              {Name: "Select", Arity: 3, ArgTypes: [3]ValueType{TypeBool, TypeInvalid, TypeInvalid}, RetType: TypeInvalid, Pure: true, NullRule: NullSpecial},
	OpCoalesce:            {Name: "Coalesce", Arity: 2, ArgTypes: [3]ValueType{TypeInvalid, TypeInvalid}, RetType: TypeInvalid, Pure: true, NullRule: NullSpecial},
	OpIsNull:              {Name: "IsNull", Arity: 1, ArgTypes: [3]ValueType{TypeInvalid}, RetType: TypeBool, Pure: true, NullRule: NullNever},
	OpIsNotNull:           {Name: "IsNotNull", Arity: 1, ArgTypes: [3]ValueType{TypeInvalid}, RetType: TypeBool, Pure: true, NullRule: NullNever},
	OpMin2:                {Name: "Min2", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, Commutative: true, NullRule: NullStrict},
	OpMax2:                {Name: "Max2", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, Commutative: true, NullRule: NullStrict},
	OpDivConst:            {Name: "DivConst", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpModConst:            {Name: "ModConst", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpInBitset64:          {Name: "InBitset64", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true},
	OpBitsetLookup:        {Name: "BitsetLookup", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict},
	OpF64ColRef:           {Name: "F64ColRef", Arity: 0, RetType: TypeFloat64, Pure: true, NullRule: NullSpecial, SIMDEligible: true, FPEligible: true},
	OpF64Const:            {Name: "F64Const", Arity: 0, RetType: TypeFloat64, Pure: true, NullRule: NullNever, SIMDEligible: true, FPEligible: true},
	OpF64Add:              {Name: "F64Add", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Sub:              {Name: "F64Sub", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Mul:              {Name: "F64Mul", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Div:              {Name: "F64Div", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Neg:              {Name: "F64Neg", Arity: 1, ArgTypes: [3]ValueType{TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Abs:              {Name: "F64Abs", Arity: 1, ArgTypes: [3]ValueType{TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Eq:               {Name: "F64Eq", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Ne:               {Name: "F64Ne", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Lt:               {Name: "F64Lt", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Le:               {Name: "F64Le", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Gt:               {Name: "F64Gt", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpF64Ge:               {Name: "F64Ge", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeBool, Pure: true, NullRule: NullStrict, SIMDEligible: true, FPEligible: true},
	OpI64ToF64:            {Name: "I64ToF64", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, FPEligible: true},
	OpPrefixEq:            {Name: "PrefixEq", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullStrict},
	OpPrefixLt:            {Name: "PrefixLt", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict},
	OpHashMix64:           {Name: "HashMix64", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpNullIf:              {Name: "NullIf", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullSpecial},
	OpIsDistinctFrom:      {Name: "IsDistinctFrom", Arity: 2, ArgTypes: [3]ValueType{TypeInt64, TypeInt64}, RetType: TypeBool, Pure: true, Commutative: true, NullRule: NullNever},
	OpF64Between:          {Name: "F64Between", Arity: 3, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64, TypeFloat64}, RetType: TypeBool, Pure: true, NullRule: NullSpecial, FPEligible: true},
	OpF64Min2:             {Name: "F64Min2", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, FPEligible: true},
	OpF64Max2:             {Name: "F64Max2", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, FPEligible: true},
	OpF64Sqrt:             {Name: "F64Sqrt", Arity: 1, ArgTypes: [3]ValueType{TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullStrict, FPEligible: true},
	OpF64Select:           {Name: "F64Select", Arity: 3, ArgTypes: [3]ValueType{TypeBool, TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullSpecial, FPEligible: true},
	OpF64Coalesce:         {Name: "F64Coalesce", Arity: 2, ArgTypes: [3]ValueType{TypeFloat64, TypeFloat64}, RetType: TypeFloat64, Pure: true, NullRule: NullSpecial, FPEligible: true},
	OpF64IsNull:           {Name: "F64IsNull", Arity: 1, ArgTypes: [3]ValueType{TypeFloat64}, RetType: TypeBool, Pure: true, NullRule: NullNever, FPEligible: true},
	OpF64IsNotNull:        {Name: "F64IsNotNull", Arity: 1, ArgTypes: [3]ValueType{TypeFloat64}, RetType: TypeBool, Pure: true, NullRule: NullNever, FPEligible: true},
	OpF64ToI64Trunc:       {Name: "F64ToI64Trunc", Arity: 1, ArgTypes: [3]ValueType{TypeFloat64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict, FPEligible: true},
	OpBitsetSlot:          {Name: "BitsetSlot", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict},
	OpParamI64:            {Name: "ParamI64", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullNever, SIMDEligible: true},
	OpParamF64:            {Name: "ParamF64", Arity: 0, RetType: TypeFloat64, Pure: true, NullRule: NullNever, SIMDEligible: true, FPEligible: true},
	OpColRefBitPacked:     {Name: "ColRefBitPacked", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial, SIMDEligible: true},
	OpColRefZigZagW:       {Name: "ColRefZigZagW", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial, SIMDEligible: true},
	OpColRefFOR:           {Name: "ColRefFOR", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial, SIMDEligible: true},
	OpHashProbeExists:     {Name: "HashProbeExists", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict},
	OpHashProbeI64:        {Name: "HashProbeI64", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpHashProbeSlotExists: {Name: "HashProbeSlotExists", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict},
	OpHashProbeSlotI64:    {Name: "HashProbeSlotI64", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeInt64, Pure: true, NullRule: NullStrict},
	OpBloomProbe:          {Name: "BloomProbe", Arity: 1, ArgTypes: [3]ValueType{TypeInt64}, RetType: TypeBool, Pure: true, NullRule: NullStrict},
	OpColRefALP:           {Name: "ColRefALP", Arity: 0, RetType: TypeFloat64, Pure: true, NullRule: NullSpecial, SIMDEligible: true, FPEligible: true},
	OpColRefFSSTEq:        {Name: "ColRefFSSTEq", Arity: 0, RetType: TypeBool, Pure: true, NullRule: NullSpecial},
	OpColRefFSSTPrefix:    {Name: "ColRefFSSTPrefix", Arity: 0, RetType: TypeBool, Pure: true, NullRule: NullSpecial},
	OpJSONBGetI64:         {Name: "JSONBGetI64", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial},
	OpJSONBGetF64:         {Name: "JSONBGetF64", Arity: 0, RetType: TypeFloat64, Pure: true, NullRule: NullSpecial, FPEligible: true},
	OpJSONBHasKey:         {Name: "JSONBHasKey", Arity: 0, RetType: TypeBool, Pure: true, NullRule: NullSpecial},
	OpJSONBTypeOf:         {Name: "JSONBTypeOf", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial},
	OpJSONBGetBool:        {Name: "JSONBGetBool", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial},
	OpJSONBStrEq:          {Name: "JSONBStrEq", Arity: 0, RetType: TypeBool, Pure: true, NullRule: NullSpecial},
	OpJSONBStrPrefix:      {Name: "JSONBStrPrefix", Arity: 0, RetType: TypeBool, Pure: true, NullRule: NullSpecial},
	OpColRefRLE:           {Name: "ColRefRLE", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial},
	OpColRefByteSlice:     {Name: "ColRefByteSlice", Arity: 0, RetType: TypeInt64, Pure: true, NullRule: NullSpecial},
	OpStrView16Cmp:        {Name: "StrView16Cmp", Arity: 0, RetType: TypeBool, Pure: true, NullRule: NullSpecial},
	OpStrViewHashProbe:    {Name: "StrViewHashProbe", Arity: 0, RetType: TypeBool, Pure: true, NullRule: NullSpecial},
}

var sinkMeta = [sinkMax]SinkMeta{
	SinkCount:                   {Name: "Count", NeedsValue: false, ValueType: TypeInvalid},
	SinkSumI64:                  {Name: "SumI64", NeedsValue: true, ValueType: TypeInt64},
	SinkMinMaxSumCount:          {Name: "MinMaxSumCount", NeedsValue: true, ValueType: TypeInt64},
	SinkFilterIndices:           {Name: "FilterIndices", NeedsValue: false, ValueType: TypeInvalid},
	SinkGroupCodeSum:            {Name: "GroupCodeSum", NeedsValue: true, ValueType: TypeInt64, NeedsGroup: true},
	SinkGroupMinMaxSumCount:     {Name: "GroupMinMaxSumCount", NeedsValue: true, ValueType: TypeInt64, NeedsGroup: true},
	SinkSumF64:                  {Name: "SumF64", NeedsValue: true, ValueType: TypeFloat64, NeedsF64: true},
	SinkMinMaxSumCountF64:       {Name: "MinMaxSumCountF64", NeedsValue: true, ValueType: TypeFloat64, NeedsF64: true},
	SinkGroupCodeSumF64:         {Name: "GroupCodeSumF64", NeedsValue: true, ValueType: TypeFloat64, NeedsGroup: true, NeedsF64: true},
	SinkHashGroupSum:            {Name: "HashGroupSum", NeedsValue: true, ValueType: TypeInt64, NeedsGroup: true},
	SinkProjectI64:              {Name: "ProjectI64", NeedsValue: true, ValueType: TypeInt64},
	SinkProjectF64:              {Name: "ProjectF64", NeedsValue: true, ValueType: TypeFloat64, NeedsF64: true},
	SinkFilterBitmask:           {Name: "FilterBitmask", NeedsValue: false, ValueType: TypeInvalid},
	SinkTopKF64:                 {Name: "TopKF64", NeedsValue: true, ValueType: TypeFloat64, NeedsF64: true},
	SinkHashGroupMinMaxSumCount: {Name: "HashGroupMinMaxSumCount", NeedsValue: true, ValueType: TypeInt64, NeedsGroup: true},
	SinkMultiAgg:                {Name: "MultiAgg", NeedsValue: false, ValueType: TypeInvalid},
	SinkHashGroupMultiAgg:       {Name: "HashGroupMultiAgg", NeedsValue: false, ValueType: TypeInvalid, NeedsGroup: true},
	SinkGroupMultiAgg:           {Name: "GroupMultiAgg", NeedsValue: false, ValueType: TypeInvalid, NeedsGroup: true},
	SinkTopKI64:                 {Name: "TopKI64", NeedsValue: true, ValueType: TypeInt64},
	SinkRadixPartition:          {Name: "RadixPartition", NeedsValue: true, ValueType: TypeInt64, NeedsGroup: true},
}

// AggOp selects one reduction inside a fused SinkMultiAgg program.
type AggOp uint8

const (
	AggNone  AggOp = iota
	AggCount       // COUNT(*) if ValueNode == -1, else COUNT(ValueNode)
	AggSumI64
	AggMinI64
	AggMaxI64
	AggSumF64
	AggMinF64
	AggMaxF64
	AggArgMaxI64 // winning (bestScore, bestRowIdx) per group in SinkHashGroupMultiAgg / SinkGroupMultiAgg (lowest rowIdx breaks ties)
	AggArgMinI64 // winning (bestScore, bestRowIdx) per group in SinkHashGroupMultiAgg / SinkGroupMultiAgg (lowest rowIdx breaks ties)
)

// AggSpec specifies one aggregate output computed in a single SinkMultiAgg pass.
type AggSpec struct {
	Op        AggOp
	ValueNode int32 // -1 only valid for AggCount (COUNT(*))
}

// AggResult stores the accumulated result for one AggSpec slot.
type AggResult struct {
	Count  uint64
	SumI64 int64
	MinI64 int64
	MaxI64 int64
	SumF64 float64
	MinF64 float64
	MaxF64 float64
	HasVal bool
}

// LookupOpMeta returns declarative metadata for op.
func LookupOpMeta(op Op) (OpMeta, bool) {
	if op <= OpInvalid || op >= opMax {
		return OpMeta{}, false
	}
	m := opMeta[op]
	return m, m.Name != ""
}

// LookupSinkMeta returns declarative metadata for s.
func LookupSinkMeta(s SinkKind) (SinkMeta, bool) {
	if s <= SinkInvalid || s >= sinkMax {
		return SinkMeta{}, false
	}
	m := sinkMeta[s]
	return m, m.Name != ""
}

// Node is one SSA instruction in topological DAG order (A, B, C < node index).
type Node struct {
	Op   Op
	Col  uint8  // OpColRef column index (0..MaxCols-1)
	A    int32  // first operand node index (-1 if unused)
	B    int32  // second operand node index (-1 if unused)
	C    int32  // third operand node index (-1 if unused)
	Imm  int64  // OpConstI64 immediate value, or OpInBitset64 base
	Mask uint64 // OpInBitset64 64-bit membership mask (bit k = base + k)
}

// Program describes a pure leaf expression DAG and its aggregation/filter sink.
// Node indices must be strictly topological (every operand < its user).
type Program struct {
	Nodes        []Node
	NumCols      int
	FilterNode   int        // -1 means all rows pass
	ValueNode    int        // -1 if unused (e.g. SinkCount / SinkFilterIndices / SinkMultiAgg)
	GroupCol     int        // column index for SinkGroupCodeSum (-1 if unused)
	GroupCol2    int        // optional second grouping column when HasGroupCol2 is true
	HasGroupCol2 bool       // enables 2-column composite key on hash-group sinks
	MaxGroups    int        // 1..MaxGroups for SinkGroupCodeSum
	Sink         SinkKind   // reduction or output sink
	FloatMode    FloatMode  // floating-point reduction semantics (default FloatStrict)
	Aggs         []AggSpec  // required (1..MaxAggs) for SinkMultiAgg
	ColRanges    []ColRange // optional per-column zone-map/interval bounds (indexed by col when ColRangeMask bit is set)
	ColRangeMask uint32     // bit c=1 means ColRanges[c] is valid; when 0, Fingerprint() is unchanged
}

// IntRange constructs an exact non-null integer ColRange [min, max].
func IntRange(min, max int64) ColRange {
	return ColRange{Min: min, Max: max}
}

// ColRangeAt returns the declared ColRange for column col when ColRangeMask bit col is set.
func (p *Program) ColRangeAt(col int) (ColRange, bool) {
	if p == nil || col < 0 || col >= MaxCols || (p.ColRangeMask&(1<<uint(col))) == 0 || col >= len(p.ColRanges) {
		return ColRange{}, false
	}
	return p.ColRanges[col], true
}

// EvalInput supplies borrowed columnar buffers and optional output slices.
// Lengths are verified before every call (both interpreted and native).
type EvalInput struct {
	RowCount          int
	RowBase           int
	Cols              [MaxCols][]int64
	F64Cols           [MaxCols][]float64       // optional float64 columns for OpF64ColRef
	CompressedCols    [MaxCols][]byte          // LSB-first packed byte pages for OpColRefBitPacked/ZigZagW/FOR
	ProbeKeys         []int64                  // read-only power-of-2 open-addressed hash table keys (OpHashProbe*)
	ProbeVals         []int64                  // read-only payload values for OpHashProbeI64
	ProbeOccupied     []uint64                 // occupancy bitset (1 bit/slot) for OpHashProbe*
	ProbeSlotKeys     [MaxProbeTables][]int64  // multi-table hash-join probe keys (OpHashProbeSlot*)
	ProbeSlotVals     [MaxProbeTables][]int64  // multi-table hash-join probe values (OpHashProbeSlotI64)
	ProbeSlotOccupied [MaxProbeTables][]uint64 // multi-table occupancy bitsets (OpHashProbeSlot*)
	BloomBlocks       [MaxBlooms][]uint32      // cache-line blocked Bloom 8-word blocks (OpBloomProbe)
	BloomBlockMask    [MaxBlooms]uint32        // power-of-2 minus 1 block mask (OpBloomProbe)
	ALPScale          [MaxCols]float64         // per-column float64 scale multiplier for OpColRefALP
	ALPExcBitmap      [MaxCols][]uint64        // optional sparse exception bitmap for OpColRefALP
	ALPExcVals        [MaxCols][]float64       // optional sparse exception float64 values for OpColRefALP
	OutTopKI64Score   []int64                  // inline heap int64 scores for SinkTopKI64 (len >= TopK)
	TopKMinMode       bool                     // false = top-K largest (DESC), true = bottom-K smallest (ASC)
	ColNulls          [MaxCols][]uint64        // optional LSB-first 64-bit word null masks (1 = NULL)
	ColNoNullMask     uint32                   // optional storage hint: bit c=1 guarantees ColNulls[c] has zero set bits
	ParamsI64         [MaxParams]int64         // runtime int64 scalar parameters for OpParamI64
	ParamsF64         [MaxParams]float64       // runtime float64 scalar parameters for OpParamF64
	Bitset            []uint64                 // read-only semi-join bitmap for OpBitsetLookup
	BitsetBits        uint64                   // logical bit length (0 => len(Bitset)*64)
	Bitsets           [MaxBitsets][]uint64     // read-only posting bitmaps for OpBitsetSlot
	BitsetSlotsBits   [MaxBitsets]uint64       // logical bit lengths per slot (0 => len(Bitsets[s])*64)
	OutIndices        []uint32                 // required for SinkFilterIndices (len >= RowCount)
	GroupSums         []int64                  // required for SinkGroupCodeSum / SinkGroupMinMaxSumCount / SinkGroupCodeSumF64 (float64 bits)
	GroupCounts       []uint64                 // required for SinkGroupCodeSum / SinkGroupMinMaxSumCount / SinkGroupCodeSumF64
	GroupMins         []int64                  // required for SinkGroupMinMaxSumCount
	GroupMaxs         []int64                  // required for SinkGroupMinMaxSumCount
	HashKeys          []int64                  // power-of-2 flat table for SinkHashGroupSum / SinkHashGroupMinMaxSumCount
	HashKeys2         []int64                  // optional second key column when Program.HasGroupCol2 is true
	HashSums          []int64                  // power-of-2 sums for SinkHashGroupSum / SinkHashGroupMinMaxSumCount
	HashCounts        []uint64                 // power-of-2 counts (0 = empty sentinel, no reserved key!)
	HashMins          []int64                  // power-of-2 mins for SinkHashGroupMinMaxSumCount
	HashMaxs          []int64                  // power-of-2 maxs for SinkHashGroupMinMaxSumCount
	HashTouched       []uint32                 // optional touched-slot indices for O(groups) clearing
	HashAggVals       [MaxAggs][]int64         // per-agg values (f64 bits for F64 aggs) for SinkHashGroupMultiAgg / SinkGroupMultiAgg
	HashAggCounts     [MaxAggs][]uint64        // per-agg non-null counts (0 = unset) for SinkHashGroupMultiAgg / SinkGroupMultiAgg
	HashAggArgRows    [MaxAggs][]int64         // winning global row index per group for AggArgMaxI64 / AggArgMinI64
	OutI64            []int64                  // output column for SinkProjectI64 (len >= RowCount)
	OutF64            []float64                // output column for SinkProjectF64 (len >= RowCount)
	OutNulls          []uint64                 // optional LSB-first null bitmap for SinkProjectI64/F64
	OutBitmask        []uint64                 // packed LSB-first selection bitmask for SinkFilterBitmask
	TopK              int                      // maximum retained rows for SinkTopKF64
	OutTopKIdx        []int32                  // min-heap row indices for SinkTopKF64 (len >= TopK)
	OutTopKScore      []float64                // min-heap float64 scores for SinkTopKF64 (len >= TopK)
	FSSTCols          [MaxFSSTCols]FSSTCol     // borrowed FSST compressed string columns
	FSSTPatterns      [MaxFSSTCols]FSSTPattern // precompiled FSST literal/prefix patterns
	JSONBCols         [MaxJSONBCols]JSONBCol   // borrowed vibeexpr/jsonb binary document columns
	JSONBKeys         [MaxJSONBCols][]byte     // object field keys indexed by OpJSONB*.Imm
	JSONBTargets      [MaxJSONBCols][]byte     // target string bytes indexed by OpJSONBStr{Eq,Prefix}.Mask
	RLECols           [MaxRLECols]RLECol       // borrowed RLE-encoded int64 columns
	ByteSliceCols     [MaxByteSliceCols]ByteSliceCol
	RadixBits         uint8     // partition count = 1 << RadixBits (1..8)
	RadixShift        uint8     // hash right shift before masking
	RadixOutKeys      [][]int64 // per-partition output key buffers for SinkRadixPartition
	RadixOutVals      [][]int64 // per-partition output value buffers for SinkRadixPartition
	RadixOutCounts    []int     // per-partition written tuple counts for SinkRadixPartition
	// Runtime per-stripe base offset added to OpColRefFOR / OpColRefALP (zero preserves prior behavior).
	CompressedBase [MaxCols]int64
	// Composable 16-byte German-style string columns/arenas/nulls/targets for OpStrView16Cmp.
	StrViewCols    [MaxStrViewCols][]StringView16
	StrViewArenas  [MaxStrViewCols][]byte
	StrViewNulls   [MaxStrViewCols][]uint64
	StrViewTargets [MaxStrViewCols][]byte
	// Read-only power-of-2 string hash sets probed by OpStrViewHashProbe.
	StrProbeTables [MaxStrProbeTables]StrProbeTable
}

// StrProbeTable is a read-only power-of-2 open-addressed hash table of
// StringView16 entries used by OpStrViewHashProbe for O(1) string/UUID
// membership probes (IN / = ANY) with zero warm allocations.
type StrProbeTable struct {
	Keys     []StringView16 // length must be 0 or a power of 2
	Arena    []byte         // backing bytes for entries with Len > StringView16MaxInline
	Occupied []uint64       // occupancy bitset (1 bit/slot, len >= (len(Keys)+63)>>6)
}

// EvalResult receives scalar aggregate outputs or written index count.
type EvalResult struct {
	Count          uint64
	Sum            int64
	Min            int64
	Max            int64
	SumF64         float64
	MinF64         float64
	MaxF64         float64
	HasMin         bool
	HashOverflow   bool
	HashGroups     uint64 // incremental distinct-group count for hash sinks
	HashTouchedLen uint64 // touched slot indices recorded (valid iff <= cap/len of HashTouched and !HashOverflow)
	TopKCutoffI64  int64  // live K-th cutoff score for SinkTopKI64
	TopKCutoffF64  float64
	HasTopKCutoff  bool
	AggResults     [MaxAggs]AggResult
}

// batchArgs matches the fixed ABI layout shared by emit_arm64.go, emit_amd64.go,
// and exec_unix.go. Every field is 8-byte aligned and contains zero Go pointers.
type batchArgs struct {
	RowCount            uint64                     // offset 0
	RowBase             uint64                     // offset 8
	Cols                [MaxCols]uintptr           // offset 16 (256 B)
	ColNulls            [MaxCols]uintptr           // offset 272 (256 B)
	OutCount            uint64                     // offset 528
	OutSum              int64                      // offset 536
	OutMin              int64                      // offset 544
	OutMax              int64                      // offset 552
	OutIndices          uintptr                    // offset 560
	GroupSums           uintptr                    // offset 568
	GroupCounts         uintptr                    // offset 576
	MaxGroups           uint64                     // offset 584
	Spill               uintptr                    // offset 592
	NullFlagPtr         uintptr                    // offset 600 (unused when bitmask)
	ColHasNull          uint64                     // offset 608 (bit c = 1 iff ColNulls[c] != 0)
	HasMin              uint64                     // offset 616 (1 iff OutMin/OutMax initialized)
	GroupMins           uintptr                    // offset 624
	GroupMaxs           uintptr                    // offset 632
	BitsetPtr           uintptr                    // offset 640 (read-only semi-join bitmap)
	BitsetBits          uint64                     // offset 648 (bounds limit in bits)
	F64Cols             [MaxCols]uintptr           // offset 656 (256 B)
	HashKeysPtr         uintptr                    // offset 912 (SinkHashGroupSum)
	HashSumsPtr         uintptr                    // offset 920 (SinkHashGroupSum)
	HashCountsPtr       uintptr                    // offset 928 (SinkHashGroupSum)
	HashCap             uint64                     // offset 936 (power of 2)
	HashOverflow        uint64                     // offset 944 (1 if table full)
	OutI64Ptr           uintptr                    // offset 952 (SinkProjectI64)
	OutF64Ptr           uintptr                    // offset 960 (SinkProjectF64)
	OutNullsPtr         uintptr                    // offset 968 (optional SinkProjectI64/F64 null bitmap)
	OutBitmaskPtr       uintptr                    // offset 976 (SinkFilterBitmask)
	BitsetSlotsPtr      [MaxBitsets]uintptr        // offset 984 (64 B, OpBitsetSlot)
	BitsetSlotsBits     [MaxBitsets]uint64         // offset 1048 (64 B, OpBitsetSlot)
	Params              [MaxParams]uint64          // offset 1112 (128 B, OpParamI64/OpParamF64)
	HashGroups          uint64                     // offset 1240 (incremental distinct group count)
	HashTouchedPtr      uintptr                    // offset 1248 (optional []uint32 touched-slot log)
	HashTouchedLen      uint64                     // offset 1256
	HashTouchedCap      uint64                     // offset 1264
	HashMinsPtr         uintptr                    // offset 1272 (SinkHashGroupMinMaxSumCount)
	HashMaxsPtr         uintptr                    // offset 1280 (SinkHashGroupMinMaxSumCount)
	MultiAggOutPtr      uintptr                    // offset 1288 ([MaxAggs]multiAggSlot)
	HashKeys2Ptr        uintptr                    // offset 1296 (optional 2nd key column when HasGroupCol2)
	HashAggValsPtr      [MaxAggs]uintptr           // offset 1304 (128 B, per-agg values for grouped multi-agg)
	HashAggCountsPtr    [MaxAggs]uintptr           // offset 1432 (128 B, per-agg counts for grouped multi-agg)
	CompressedCols      [MaxCols]uintptr           // offset 1560 (256 B, OpColRefBitPacked/ZigZagW/FOR)
	ProbeKeysPtr        uintptr                    // offset 1816 (OpHashProbe*)
	ProbeValsPtr        uintptr                    // offset 1824 (OpHashProbeI64)
	ProbeOccupiedPtr    uintptr                    // offset 1832 (OpHashProbe*)
	ProbeCap            uint64                     // offset 1840 (power of 2, scalar — NOT a pointer!)
	ProbeSlotKeysPtr    [MaxProbeTables]uintptr    // offset 1848 (32 B, OpHashProbeSlot*)
	ProbeSlotValsPtr    [MaxProbeTables]uintptr    // offset 1880 (32 B, OpHashProbeSlotI64)
	ProbeSlotOccPtr     [MaxProbeTables]uintptr    // offset 1912 (32 B, OpHashProbeSlot*)
	ProbeSlotCap        [MaxProbeTables]uint64     // offset 1944 (32 B, power of 2, scalar — NOT pointers!)
	BloomBlocksPtr      [MaxBlooms]uintptr         // offset 1976 (32 B, OpBloomProbe)
	BloomBlockMask      [MaxBlooms]uint64          // offset 2008 (32 B, scalar — NOT pointers!)
	ALPScale            [MaxCols]uint64            // offset 2040 (256 B, float64 bits, scalar — NOT pointers!)
	ALPExcBitmapPtr     [MaxCols]uintptr           // offset 2296 (256 B, OpColRefALP)
	ALPExcValsPtr       [MaxCols]uintptr           // offset 2552 (256 B, OpColRefALP)
	CompressedBase      [MaxCols]int64             // offset 2808 (256 B, scalar — NOT pointers!)
	StrViewColsPtr      [MaxStrViewCols]uintptr    // offset 3064 (64 B, OpStrView16Cmp)
	StrViewArenaPtr     [MaxStrViewCols]uintptr    // offset 3128 (64 B, OpStrView16Cmp)
	StrViewNullsPtr     [MaxStrViewCols]uintptr    // offset 3192 (64 B, OpStrView16Cmp)
	StrViewTargetPtr    [MaxStrViewCols]uintptr    // offset 3256 (64 B, OpStrView16Cmp)
	StrViewArenaLen     [MaxStrViewCols]uint64     // offset 3320 (64 B, scalar — NOT pointers!)
	StrViewTargetLen    [MaxStrViewCols]uint64     // offset 3384 (64 B, scalar — NOT pointers!)
	StrViewTargetPrefix [MaxStrViewCols]uint64     // offset 3448 (64 B, uint32 BE zero-extended, scalar)
	StrViewTargetTail   [MaxStrViewCols]uint64     // offset 3512 (64 B, bytes 4..11 BE, scalar)
	StrProbeKeysPtr     [MaxStrProbeTables]uintptr // offset 3576 (32 B, OpStrViewHashProbe)
	StrProbeArenaPtr    [MaxStrProbeTables]uintptr // offset 3608 (32 B, OpStrViewHashProbe)
	StrProbeOccPtr      [MaxStrProbeTables]uintptr // offset 3640 (32 B, OpStrViewHashProbe)
	StrProbeCap         [MaxStrProbeTables]uint64  // offset 3672 (32 B, power of 2, scalar — NOT pointers!)
	StrProbeArenaLen    [MaxStrProbeTables]uint64  // offset 3704 (32 B, scalar — NOT pointers!)
	HashAggArgRowsPtr   [MaxAggs]uintptr           // offset 3736 (128 B, AggArgMaxI64/AggArgMinI64)
	CompressLUTPtr      uintptr                    // offset 3864 (8 B, read-only 256B compressLUT16)
}

const (
	offRowCount            = 0
	offRowBase             = 8
	offCols                = 16
	offColNulls            = 272
	offOutCount            = 528
	offOutSum              = 536
	offOutMin              = 544
	offOutMax              = 552
	offOutIndices          = 560
	offGroupSums           = 568
	offGroupCounts         = 576
	offMaxGroups           = 584
	offSpill               = 592
	offColHasNull          = 608
	offHasMin              = 616
	offGroupMins           = 624
	offGroupMaxs           = 632
	offBitsetPtr           = 640
	offBitsetBits          = 648
	offF64Cols             = 656
	offHashKeysPtr         = 912
	offHashSumsPtr         = 920
	offHashCountsPtr       = 928
	offHashCap             = 936
	offHashOverflow        = 944
	offOutI64Ptr           = 952
	offOutF64Ptr           = 960
	offOutNullsPtr         = 968
	offOutBitmaskPtr       = 976
	offBitsetSlotsPtr      = 984
	offBitsetSlotsBits     = 1048
	offParams              = 1112
	offHashGroups          = 1240
	offHashTouchedPtr      = 1248
	offHashTouchedLen      = 1256
	offHashTouchedCap      = 1264
	offHashMinsPtr         = 1272
	offHashMaxsPtr         = 1280
	offMultiAggOutPtr      = 1288
	offHashKeys2Ptr        = 1296
	offHashAggValsPtr      = 1304
	offHashAggCountsPtr    = 1432
	offCompressedCols      = 1560
	offProbeKeysPtr        = 1816
	offProbeValsPtr        = 1824
	offProbeOccupiedPtr    = 1832
	offProbeCap            = 1840
	offProbeSlotKeysPtr    = 1848
	offProbeSlotValsPtr    = 1880
	offProbeSlotOccPtr     = 1912
	offProbeSlotCap        = 1944
	offBloomBlocksPtr      = 1976
	offBloomBlockMask      = 2008
	offALPScale            = 2040
	offALPExcBitmapPtr     = 2296
	offALPExcValsPtr       = 2552
	offCompressedBase      = 2808
	offStrViewColsPtr      = 3064
	offStrViewArenaPtr     = 3128
	offStrViewNullsPtr     = 3192
	offStrViewTargetPtr    = 3256
	offStrViewArenaLen     = 3320
	offStrViewTargetLen    = 3384
	offStrViewTargetPrefix = 3448
	offStrViewTargetTail   = 3512
	offStrProbeKeysPtr     = 3576
	offStrProbeArenaPtr    = 3608
	offStrProbeOccPtr      = 3640
	offStrProbeCap         = 3672
	offStrProbeArenaLen    = 3704
	offHashAggArgRowsPtr   = 3736
	offCompressLUTPtr      = 3864
	batchArgsSize          = 3872
)

// isBatchArgsPointerOffset is the single authoritative predicate identifying
// 8-byte-aligned uintptr pointer fields inside batchArgs. Both ARM64 and AMD64
// verifiers consult it so scalar offsets (such as CompressedBase, ALPScale,
// ProbeCap, and StrViewTargetLen) can never be mistaken for trusted pointers.
func isBatchArgsPointerOffset(off uint32) bool {
	if off%8 != 0 || off >= batchArgsSize {
		return false
	}
	return (off >= offCols && off < offOutCount) ||
		off == offOutIndices || off == offGroupSums || off == offGroupCounts ||
		off == offSpill || off == 600 /* NullFlagPtr */ ||
		off == offGroupMins || off == offGroupMaxs ||
		off == offBitsetPtr ||
		(off >= offF64Cols && off < offHashKeysPtr) ||
		off == offHashKeysPtr || off == offHashSumsPtr || off == offHashCountsPtr ||
		off == offOutI64Ptr || off == offOutF64Ptr || off == offOutNullsPtr || off == offOutBitmaskPtr ||
		(off >= offBitsetSlotsPtr && off < offBitsetSlotsBits) ||
		off == offHashTouchedPtr || off == offHashMinsPtr || off == offHashMaxsPtr ||
		off == offMultiAggOutPtr || off == offHashKeys2Ptr ||
		(off >= offHashAggValsPtr && off < offProbeKeysPtr) ||
		off == offProbeKeysPtr || off == offProbeValsPtr || off == offProbeOccupiedPtr ||
		(off >= offProbeSlotKeysPtr && off < offProbeSlotCap) ||
		(off >= offBloomBlocksPtr && off < offBloomBlockMask) ||
		(off >= offALPExcBitmapPtr && off < offCompressedBase) ||
		(off >= offStrViewColsPtr && off < offStrViewArenaLen) ||
		(off >= offStrProbeKeysPtr && off < offStrProbeCap) ||
		(off >= offHashAggArgRowsPtr && off < batchArgsSize)
}

// compressLUT16 maps a 4-bit match mask m in [0..15] to the 16-byte TBL/VPSHUFB
// permutation that compacts matching 32-bit lanes [0..3] to the front of a
// 128-bit register. Trailing lanes hold 0x80 (zeroed by VPSHUFB / out-of-range TBL).
var compressLUT16 = func() [16][16]byte {
	var t [16][16]byte
	for m := range 16 {
		out := 0
		for lane := range 4 {
			if (m & (1 << uint(lane))) != 0 {
				base := byte(lane * 4)
				t[m][out*4+0] = base + 0
				t[m][out*4+1] = base + 1
				t[m][out*4+2] = base + 2
				t[m][out*4+3] = base + 3
				out++
			}
		}
		for ; out < 4; out++ {
			t[m][out*4+0] = 0x80
			t[m][out*4+1] = 0x80
			t[m][out*4+2] = 0x80
			t[m][out*4+3] = 0x80
		}
	}
	return t
}()

func isStrViewTargetLenOffset(off uint32) bool {
	return off >= offStrViewTargetLen && off < offStrViewTargetPrefix && off%8 == 0
}

func isStrViewArenaLenOffset(off uint32) bool {
	return off >= offStrViewArenaLen && off < offStrViewTargetLen && off%8 == 0
}

func isProbeSlotCapOffset(off uint32) bool {
	return ((off >= offProbeSlotCap && off < offBloomBlocksPtr) ||
		(off >= offStrProbeCap && off < offStrProbeArenaLen)) && off%8 == 0
}

// Fingerprint returns a canonical 64-bit xxHash64 digest of the IR program.
func (p *Program) Fingerprint() uint64 {
	if p == nil {
		return 0
	}
	var buf [32]byte
	var d xxhash.Digest
	d.Reset()
	binary.LittleEndian.PutUint32(buf[0:4], uint32(p.NumCols))
	binary.LittleEndian.PutUint32(buf[4:8], uint32(p.FilterNode))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(p.ValueNode))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(p.GroupCol))
	binary.LittleEndian.PutUint32(buf[16:20], uint32(p.MaxGroups))
	buf[20] = byte(p.Sink)
	buf[21] = byte(len(p.Aggs))
	if p.HasGroupCol2 {
		buf[22] = 1
		buf[23] = byte(p.GroupCol2)
	}
	binary.LittleEndian.PutUint32(buf[24:28], uint32(len(p.Nodes)))
	buf[28] = byte(p.FloatMode)
	_, _ = d.Write(buf[:29])
	for i := range p.Nodes {
		n := &p.Nodes[i]
		buf[0] = byte(n.Op)
		buf[1] = n.Col
		binary.LittleEndian.PutUint32(buf[4:8], uint32(n.A))
		binary.LittleEndian.PutUint32(buf[8:12], uint32(n.B))
		binary.LittleEndian.PutUint32(buf[12:16], uint32(n.C))
		binary.LittleEndian.PutUint64(buf[16:24], uint64(n.Imm))
		binary.LittleEndian.PutUint64(buf[24:32], n.Mask)
		_, _ = d.Write(buf[:32])
	}
	for i := range p.Aggs {
		buf[0] = byte(p.Aggs[i].Op)
		binary.LittleEndian.PutUint32(buf[4:8], uint32(p.Aggs[i].ValueNode))
		_, _ = d.Write(buf[:8])
	}
	if p.ColRangeMask != 0 {
		binary.LittleEndian.PutUint32(buf[0:4], p.ColRangeMask)
		_, _ = d.Write(buf[:4])
		for c := range MaxCols {
			if (p.ColRangeMask & (1 << uint(c))) == 0 {
				continue
			}
			var r ColRange
			if c < len(p.ColRanges) {
				r = p.ColRanges[c]
			}
			binary.LittleEndian.PutUint64(buf[0:8], uint64(r.Min))
			binary.LittleEndian.PutUint64(buf[8:16], uint64(r.Max))
			buf[16] = 0
			if r.HasNulls {
				buf[16] = 1
			}
			_, _ = d.Write(buf[:17])
		}
	}
	return d.Sum64()
}

// Equal reports exact canonical structural equality between p and other with
// zero allocations. Used to eliminate probabilistic fingerprint collisions.
func (p *Program) Equal(other *Program) bool {
	if p == other {
		return true
	}
	if p == nil || other == nil {
		return false
	}
	if p.NumCols != other.NumCols ||
		p.FilterNode != other.FilterNode ||
		p.ValueNode != other.ValueNode ||
		p.GroupCol != other.GroupCol ||
		p.HasGroupCol2 != other.HasGroupCol2 ||
		(p.HasGroupCol2 && p.GroupCol2 != other.GroupCol2) ||
		p.MaxGroups != other.MaxGroups ||
		p.Sink != other.Sink ||
		p.FloatMode != other.FloatMode ||
		p.ColRangeMask != other.ColRangeMask ||
		len(p.Nodes) != len(other.Nodes) ||
		len(p.Aggs) != len(other.Aggs) {
		return false
	}
	if p.ColRangeMask != 0 {
		for c := range MaxCols {
			if (p.ColRangeMask & (1 << uint(c))) == 0 {
				continue
			}
			a, _ := p.ColRangeAt(c)
			b, _ := other.ColRangeAt(c)
			if a != b {
				return false
			}
		}
	}
	for i := range p.Nodes {
		if p.Nodes[i] != other.Nodes[i] {
			return false
		}
	}
	for i := range p.Aggs {
		if p.Aggs[i] != other.Aggs[i] {
			return false
		}
	}
	return true
}

// CheckBounds validates caller-owned slices against the program before execution.
func (p *Program) CheckBounds(in *EvalInput) error {
	if p == nil || in == nil {
		return ErrBounds
	}
	if in.RowCount < 0 {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	var usedColMask uint32
	var f64Mask uint32
	var compMask uint32
	var compWidth [MaxCols]uint8
	var slotMask uint8
	var probeSlotMask uint8
	var probeSlotValMask uint8
	var bloomSlotMask uint8
	var strViewColMask uint8
	var strProbeSlotMask uint8
	var alpMask uint32
	usesBitset := false
	usesProbe := false
	usesProbeVals := false
	for i := range p.Nodes {
		switch p.Nodes[i].Op {
		case OpColRef:
			c := p.Nodes[i].Col
			if int(c) < p.NumCols && int(c) < MaxCols {
				usedColMask |= uint32(1) << uint(c)
			}
		case OpF64ColRef:
			c := p.Nodes[i].Col
			if int(c) < p.NumCols && int(c) < MaxCols {
				usedColMask |= uint32(1) << uint(c)
				f64Mask |= uint32(1) << uint(c)
			}
		case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR, OpColRefALP:
			c := p.Nodes[i].Col
			w := p.Nodes[i].Mask
			if !isValidPackedWidth(w) || int(c) >= p.NumCols {
				return ErrInvalidIR
			}
			usedColMask |= uint32(1) << uint(c)
			compMask |= uint32(1) << uint(c)
			compWidth[c] = uint8(w)
			if p.Nodes[i].Op == OpColRefALP {
				alpMask |= uint32(1) << uint(c)
			}
		case OpBitsetLookup:
			usesBitset = true
		case OpBitsetSlot:
			s := p.Nodes[i].Imm
			if s < 0 || s >= MaxBitsets {
				return ErrInvalidIR
			}
			slotMask |= 1 << uint8(s)
		case OpHashProbeExists:
			usesProbe = true
		case OpHashProbeI64:
			usesProbe = true
			usesProbeVals = true
		case OpHashProbeSlotExists:
			s := p.Nodes[i].Imm
			if s < 0 || s >= MaxProbeTables {
				return ErrInvalidIR
			}
			probeSlotMask |= 1 << uint8(s)
		case OpHashProbeSlotI64:
			s := p.Nodes[i].Imm
			if s < 0 || s >= MaxProbeTables {
				return ErrInvalidIR
			}
			probeSlotMask |= 1 << uint8(s)
			probeSlotValMask |= 1 << uint8(s)
		case OpBloomProbe:
			s := p.Nodes[i].Imm
			if s < 0 || s >= MaxBlooms {
				return ErrInvalidIR
			}
			bloomSlotMask |= 1 << uint8(s)
		case OpJSONBGetI64, OpJSONBGetF64, OpJSONBHasKey, OpJSONBTypeOf, OpJSONBGetBool:
			n := p.Nodes[i]
			if int(n.Col) >= MaxJSONBCols || n.Imm < 0 || n.Imm >= MaxJSONBCols {
				return ErrInvalidIR
			}
		case OpJSONBStrEq, OpJSONBStrPrefix:
			n := p.Nodes[i]
			if int(n.Col) >= MaxJSONBCols || n.Imm < 0 || n.Imm >= MaxJSONBCols || n.Mask >= MaxJSONBCols {
				return ErrInvalidIR
			}
		case OpStrView16Cmp:
			c := p.Nodes[i].Col
			t := p.Nodes[i].Imm
			op := StrView16Op(p.Nodes[i].Mask)
			if int(c) >= MaxStrViewCols || t < 0 || t >= MaxStrViewCols || op < StrOpEq || op > StrOpIContains {
				return ErrInvalidIR
			}
			strViewColMask |= 1 << c
		case OpStrViewHashProbe:
			c := p.Nodes[i].Col
			t := p.Nodes[i].Imm
			if int(c) >= MaxStrViewCols || t < 0 || t >= MaxStrProbeTables {
				return ErrInvalidIR
			}
			strViewColMask |= 1 << c
			strProbeSlotMask |= 1 << uint8(t)
		}
	}
	if p.GroupCol >= 0 && p.GroupCol < p.NumCols && p.GroupCol < MaxCols {
		usedColMask |= uint32(1) << uint(p.GroupCol)
	}
	if p.HasGroupCol2 && p.GroupCol2 >= 0 && p.GroupCol2 < p.NumCols && p.GroupCol2 < MaxCols {
		usedColMask |= uint32(1) << uint(p.GroupCol2)
	}
	return p.checkBoundsWithMetaV4(in, usedColMask, f64Mask, compMask, alpMask, compWidth, usesBitset, slotMask, usesProbe, usesProbeVals, probeSlotMask, probeSlotValMask, bloomSlotMask, strViewColMask, strProbeSlotMask)
}

func isValidPackedWidth(w uint64) bool {
	return w == 2 || w == 4 || w == 8 || w == 16 || w == 32
}

func (p *Program) checkBoundsWithMeta(in *EvalInput, usedColMask, f64Mask uint32, usesBitset bool, slotMask uint8) error {
	var zeroW [MaxCols]uint8
	return p.checkBoundsWithMetaV3(in, usedColMask, f64Mask, 0, 0, zeroW, usesBitset, slotMask, false, false, 0, 0, 0, 0)
}

func (p *Program) checkBoundsWithMetaExt(in *EvalInput, usedColMask, f64Mask, compMask uint32, compWidth [MaxCols]uint8, usesBitset bool, slotMask uint8, usesProbe, usesProbeVals bool) error {
	return p.checkBoundsWithMetaV3(in, usedColMask, f64Mask, compMask, 0, compWidth, usesBitset, slotMask, usesProbe, usesProbeVals, 0, 0, 0, 0)
}

func (p *Program) checkBoundsWithMetaV2(in *EvalInput, usedColMask, f64Mask, compMask, alpMask uint32, compWidth [MaxCols]uint8, usesBitset bool, slotMask uint8, usesProbe, usesProbeVals bool, probeSlotMask, probeSlotValMask, bloomSlotMask uint8) error {
	return p.checkBoundsWithMetaV3(in, usedColMask, f64Mask, compMask, alpMask, compWidth, usesBitset, slotMask, usesProbe, usesProbeVals, probeSlotMask, probeSlotValMask, bloomSlotMask, 0)
}

func (p *Program) checkBoundsWithMetaV3(in *EvalInput, usedColMask, f64Mask, compMask, alpMask uint32, compWidth [MaxCols]uint8, usesBitset bool, slotMask uint8, usesProbe, usesProbeVals bool, probeSlotMask, probeSlotValMask, bloomSlotMask, strViewColMask uint8) error {
	return p.checkBoundsWithMetaV4(in, usedColMask, f64Mask, compMask, alpMask, compWidth, usesBitset, slotMask, usesProbe, usesProbeVals, probeSlotMask, probeSlotValMask, bloomSlotMask, strViewColMask, 0)
}

func (p *Program) checkBoundsWithMetaV4(in *EvalInput, usedColMask, f64Mask, compMask, alpMask uint32, compWidth [MaxCols]uint8, usesBitset bool, slotMask uint8, usesProbe, usesProbeVals bool, probeSlotMask, probeSlotValMask, bloomSlotMask, strViewColMask, strProbeSlotMask uint8) error {
	needWords := (in.RowCount + 63) >> 6
	for c := range p.NumCols {
		bit := uint32(1) << uint(c)
		if (usedColMask & bit) == 0 {
			continue
		}
		if (f64Mask & bit) != 0 {
			if len(in.F64Cols[c]) < in.RowCount {
				return ErrBounds
			}
		} else if (compMask & bit) != 0 {
			needBytes := (in.RowCount*int(compWidth[c]) + 7) >> 3
			if len(in.CompressedCols[c]) < needBytes {
				return ErrBounds
			}
			if (alpMask & bit) != 0 {
				if len(in.ALPExcBitmap[c]) > 0 && (len(in.ALPExcBitmap[c]) < needWords || len(in.ALPExcVals[c]) < in.RowCount) {
					return ErrBounds
				}
			}
		} else if len(in.Cols[c]) < in.RowCount {
			return ErrBounds
		}
		if len(in.ColNulls[c]) > 0 && len(in.ColNulls[c]) < needWords {
			return ErrBounds
		}
	}
	if usesProbe && len(in.ProbeKeys) > 0 {
		pc := len(in.ProbeKeys)
		if (pc & (pc - 1)) != 0 {
			return ErrBounds
		}
		needOcc := (pc + 63) >> 6
		if len(in.ProbeOccupied) < needOcc {
			return ErrBounds
		}
		if usesProbeVals && len(in.ProbeVals) < pc {
			return ErrBounds
		}
	}
	if probeSlotMask != 0 {
		for s := range MaxProbeTables {
			bit := uint8(1) << uint8(s)
			if (probeSlotMask & bit) == 0 {
				continue
			}
			pc := len(in.ProbeSlotKeys[s])
			if pc == 0 {
				continue
			}
			if (pc & (pc - 1)) != 0 {
				return ErrBounds
			}
			needOcc := (pc + 63) >> 6
			if len(in.ProbeSlotOccupied[s]) < needOcc {
				return ErrBounds
			}
			if (probeSlotValMask&bit) != 0 && len(in.ProbeSlotVals[s]) < pc {
				return ErrBounds
			}
		}
	}
	if bloomSlotMask != 0 {
		for s := range MaxBlooms {
			if (bloomSlotMask & (1 << uint8(s))) == 0 {
				continue
			}
			nb := len(in.BloomBlocks[s])
			if nb == 0 {
				continue
			}
			if nb&7 != 0 {
				return ErrBounds
			}
			numBlocks := uint32(nb >> 3)
			if (numBlocks&(numBlocks-1)) != 0 || in.BloomBlockMask[s] >= numBlocks {
				return ErrBounds
			}
		}
	}
	if strViewColMask != 0 {
		for s := range MaxStrViewCols {
			if (strViewColMask & (1 << uint8(s))) == 0 {
				continue
			}
			if len(in.StrViewCols[s]) < in.RowCount {
				return ErrBounds
			}
			if len(in.StrViewNulls[s]) > 0 && len(in.StrViewNulls[s]) < needWords {
				return ErrBounds
			}
		}
	}
	if strProbeSlotMask != 0 {
		for s := range MaxStrProbeTables {
			if (strProbeSlotMask & (1 << uint8(s))) == 0 {
				continue
			}
			tbl := &in.StrProbeTables[s]
			pc := len(tbl.Keys)
			if pc == 0 {
				continue
			}
			if (pc & (pc - 1)) != 0 {
				return ErrBounds
			}
			if len(tbl.Occupied) < (pc+63)>>6 {
				return ErrBounds
			}
		}
	}
	if usesBitset && in.BitsetBits > uint64(len(in.Bitset))*64 {
		return ErrBounds
	}
	if slotMask != 0 {
		for s := range MaxBitsets {
			if (slotMask&(1<<uint8(s))) != 0 && in.BitsetSlotsBits[s] > uint64(len(in.Bitsets[s]))*64 {
				return ErrBounds
			}
		}
	}
	switch p.Sink {
	case SinkFilterIndices:
		if len(in.OutIndices) < in.RowCount {
			return ErrBounds
		}
	case SinkGroupCodeSum, SinkGroupCodeSumF64:
		if p.GroupCol < 0 || p.GroupCol >= p.NumCols ||
			len(in.Cols[p.GroupCol]) < in.RowCount ||
			len(in.GroupSums) < p.MaxGroups || len(in.GroupCounts) < p.MaxGroups {
			return ErrBounds
		}
	case SinkGroupMinMaxSumCount:
		if p.GroupCol < 0 || p.GroupCol >= p.NumCols ||
			len(in.Cols[p.GroupCol]) < in.RowCount ||
			len(in.GroupSums) < p.MaxGroups || len(in.GroupCounts) < p.MaxGroups ||
			len(in.GroupMins) < p.MaxGroups || len(in.GroupMaxs) < p.MaxGroups {
			return ErrBounds
		}
	case SinkHashGroupSum:
		hc := len(in.HashKeys)
		if hc == 0 || (hc&(hc-1)) != 0 ||
			len(in.HashSums) < hc || len(in.HashCounts) < hc ||
			p.GroupCol < 0 || p.GroupCol >= p.NumCols ||
			len(in.Cols[p.GroupCol]) < in.RowCount {
			return ErrBounds
		}
		if p.HasGroupCol2 && (len(in.HashKeys2) < hc || p.GroupCol2 < 0 || p.GroupCol2 >= p.NumCols || len(in.Cols[p.GroupCol2]) < in.RowCount) {
			return ErrBounds
		}
	case SinkHashGroupMinMaxSumCount:
		hc := len(in.HashKeys)
		if hc == 0 || (hc&(hc-1)) != 0 ||
			len(in.HashSums) < hc || len(in.HashCounts) < hc ||
			len(in.HashMins) < hc || len(in.HashMaxs) < hc ||
			p.GroupCol < 0 || p.GroupCol >= p.NumCols ||
			len(in.Cols[p.GroupCol]) < in.RowCount {
			return ErrBounds
		}
		if p.HasGroupCol2 && (len(in.HashKeys2) < hc || p.GroupCol2 < 0 || p.GroupCol2 >= p.NumCols || len(in.Cols[p.GroupCol2]) < in.RowCount) {
			return ErrBounds
		}
	case SinkProjectI64:
		if len(in.OutI64) < in.RowCount || (len(in.OutNulls) > 0 && len(in.OutNulls) < needWords) {
			return ErrBounds
		}
	case SinkProjectF64:
		if len(in.OutF64) < in.RowCount || (len(in.OutNulls) > 0 && len(in.OutNulls) < needWords) {
			return ErrBounds
		}
	case SinkFilterBitmask:
		if len(in.OutBitmask) < needWords {
			return ErrBounds
		}
	case SinkTopKF64:
		if in.TopK < 0 || (in.TopK > 0 && (len(in.OutTopKIdx) < in.TopK || len(in.OutTopKScore) < in.TopK)) {
			return ErrBounds
		}
	case SinkTopKI64:
		if in.TopK < 0 || (in.TopK > 0 && (len(in.OutTopKIdx) < in.TopK || len(in.OutTopKI64Score) < in.TopK)) {
			return ErrBounds
		}
	case SinkRadixPartition:
		if in.RadixBits == 0 || in.RadixBits > 8 {
			return ErrBounds
		}
		parts := 1 << in.RadixBits
		if len(in.RadixOutKeys) < parts || len(in.RadixOutVals) < parts || len(in.RadixOutCounts) < parts {
			return ErrBounds
		}
		if p.GroupCol < 0 || p.GroupCol >= p.NumCols || len(in.Cols[p.GroupCol]) < in.RowCount {
			return ErrBounds
		}
	case SinkMultiAgg:
		if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
			return ErrInvalidIR
		}
	case SinkHashGroupMultiAgg:
		if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
			return ErrInvalidIR
		}
		hc := len(in.HashKeys)
		if hc == 0 || (hc&(hc-1)) != 0 ||
			len(in.HashCounts) < hc ||
			p.GroupCol < 0 || p.GroupCol >= p.NumCols ||
			len(in.Cols[p.GroupCol]) < in.RowCount {
			return ErrBounds
		}
		if p.HasGroupCol2 && (len(in.HashKeys2) < hc || p.GroupCol2 < 0 || p.GroupCol2 >= p.NumCols || len(in.Cols[p.GroupCol2]) < in.RowCount) {
			return ErrBounds
		}
		for ai, a := range p.Aggs {
			if len(in.HashAggCounts[ai]) < hc {
				return ErrBounds
			}
			if a.Op != AggCount && len(in.HashAggVals[ai]) < hc {
				return ErrBounds
			}
			if (a.Op == AggArgMaxI64 || a.Op == AggArgMinI64) && len(in.HashAggArgRows[ai]) < hc {
				return ErrBounds
			}
		}
	case SinkGroupMultiAgg:
		if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
			return ErrInvalidIR
		}
		if p.GroupCol < 0 || p.GroupCol >= p.NumCols ||
			len(in.Cols[p.GroupCol]) < in.RowCount {
			return ErrBounds
		}
		for ai, a := range p.Aggs {
			if len(in.HashAggCounts[ai]) < p.MaxGroups {
				return ErrBounds
			}
			if a.Op != AggCount && len(in.HashAggVals[ai]) < p.MaxGroups {
				return ErrBounds
			}
			if (a.Op == AggArgMaxI64 || a.Op == AggArgMinI64) && len(in.HashAggArgRows[ai]) < p.MaxGroups {
				return ErrBounds
			}
		}
	}
	return nil
}

// ColRef returns a column-load node.
func ColRef(col uint8) Node { return Node{Op: OpColRef, Col: col, A: -1, B: -1, C: -1} }

// ConstI64 returns an int64 literal node.
func ConstI64(v int64) Node { return Node{Op: OpConstI64, Imm: v, A: -1, B: -1, C: -1} }

// Unary returns a 1-operand DAG node.
func Unary(op Op, a int32) Node { return Node{Op: op, A: a, B: -1, C: -1} }

// Binary returns a 2-operand DAG node.
func Binary(op Op, a, b int32) Node { return Node{Op: op, A: a, B: b, C: -1} }

// Ternary returns a 3-operand DAG node (OpBetween, OpSelect).
func Ternary(op Op, a, b, c int32) Node { return Node{Op: op, A: a, B: b, C: c} }

// InBitset64 returns a branchless 64-bit membership test node matching
// uint64(a - base) < 64 && ((mask >> uint64(a - base)) & 1) != 0.
func InBitset64(a int32, base int64, mask uint64) Node {
	return Node{Op: OpInBitset64, A: a, B: -1, C: -1, Imm: base, Mask: mask}
}

// BitsetLookup returns a bounds-checked semi-join bitmap probe node on EvalInput.Bitset.
func BitsetLookup(a int32) Node {
	return Node{Op: OpBitsetLookup, A: a, B: -1, C: -1}
}

// BitsetSlot returns a bounds-checked multi-bitmap probe node on EvalInput.Bitsets[slot].
func BitsetSlot(slot uint8, a int32) Node {
	return Node{Op: OpBitsetSlot, Imm: int64(slot), A: a, B: -1, C: -1}
}

// F64ColRef returns a float64 column-load node.
func F64ColRef(col uint8) Node {
	return Node{Op: OpF64ColRef, Col: col, A: -1, B: -1, C: -1}
}

// F64Const returns a float64 literal node storing IEEE-754 bits in Imm.
func F64Const(v float64) Node {
	return Node{Op: OpF64Const, Imm: int64(math.Float64bits(v)), A: -1, B: -1, C: -1}
}

// ParamI64 returns a runtime int64 scalar parameter node reading EvalInput.ParamsI64[slot].
func ParamI64(slot int) Node {
	return Node{Op: OpParamI64, Imm: int64(slot), A: -1, B: -1, C: -1}
}

// ParamF64 returns a runtime float64 scalar parameter node reading EvalInput.ParamsF64[slot].
func ParamF64(slot int) Node {
	return Node{Op: OpParamF64, Imm: int64(slot), A: -1, B: -1, C: -1}
}

// ColRefBitPacked returns a zero-decompression unsigned bit-packed column load
// node reading width-bit (2, 4, 8, 16, or 32) LSB-first integers from CompressedCols[col].
func ColRefBitPacked(col uint8, width uint64) Node {
	return Node{Op: OpColRefBitPacked, Col: col, Mask: width, A: -1, B: -1, C: -1}
}

// ColRefZigZagW returns a zero-decompression zigzag-encoded packed column load
// node reading width-bit (2, 4, 8, 16, or 32) LSB-first integers from CompressedCols[col].
func ColRefZigZagW(col uint8, width uint64) Node {
	return Node{Op: OpColRefZigZagW, Col: col, Mask: width, A: -1, B: -1, C: -1}
}

// ColRefFOR returns a zero-decompression frame-of-reference packed column load
// node reading width-bit (2, 4, 8, 16, or 32) LSB-first unsigned integers from
// CompressedCols[col] and adding base.
func ColRefFOR(col uint8, width uint64, base int64) Node {
	return Node{Op: OpColRefFOR, Col: col, Mask: width, Imm: base, A: -1, B: -1, C: -1}
}

// HashProbeExists returns a read-only open-addressed hash-table membership probe
// over EvalInput.ProbeKeys / EvalInput.ProbeOccupied.
func HashProbeExists(key int32) Node {
	return Node{Op: OpHashProbeExists, A: key, B: -1, C: -1}
}

// HashProbeI64 returns a read-only open-addressed hash-join payload lookup over
// EvalInput.ProbeKeys / EvalInput.ProbeVals / EvalInput.ProbeOccupied.
// Returns SQL NULL when key is NULL or not found.
func HashProbeI64(key int32) Node {
	return Node{Op: OpHashProbeI64, A: key, B: -1, C: -1}
}

// HashProbeSlotExists returns a multi-table semi-join hash probe on slot (0..MaxProbeTables-1).
func HashProbeSlotExists(slot uint8, key int32) Node {
	return Node{Op: OpHashProbeSlotExists, Imm: int64(slot), A: key, B: -1, C: -1}
}

// HashProbeSlotI64 returns a multi-table hash-join payload lookup on slot (0..MaxProbeTables-1).
func HashProbeSlotI64(slot uint8, key int32) Node {
	return Node{Op: OpHashProbeSlotI64, Imm: int64(slot), A: key, B: -1, C: -1}
}

// BloomProbe returns a single-cache-line blocked Bloom filter membership test on slot (0..MaxBlooms-1).
func BloomProbe(slot uint8, key int32) Node {
	return Node{Op: OpBloomProbe, Imm: int64(slot), A: key, B: -1, C: -1}
}

// ColRefALP returns a zero-decompression ALP float64 column load node reading
// width-bit (2,4,8,16,32) unsigned integers from CompressedCols[col], adding base,
// multiplying by EvalInput.ALPScale[col], and overriding exception rows via ALPExcBitmap/ALPExcVals.
func ColRefALP(col uint8, width uint64, base int64) Node {
	return Node{Op: OpColRefALP, Col: col, Mask: width, Imm: base, A: -1, B: -1, C: -1}
}

// StrView16Cmp returns a composable 16-byte German-style string comparison node
// comparing EvalInput.StrViewCols[col] (backed by StrViewArenas[col] and optional
// StrViewNulls[col]) against EvalInput.StrViewTargets[targetSlot] using op.
// SQL 3VL semantics: NULL row produces NULL bool.
func StrView16Cmp(col uint8, op StrView16Op, targetSlot int) Node {
	return Node{Op: OpStrView16Cmp, Col: col, Mask: uint64(op), Imm: int64(targetSlot), A: -1, B: -1, C: -1}
}

// StrViewHashProbe returns a composable read-only string hash-set membership
// probe node testing EvalInput.StrViewCols[col] against EvalInput.StrProbeTables[tableSlot].
// SQL 3VL semantics: NULL row produces NULL bool.
func StrViewHashProbe(col uint8, tableSlot int) Node {
	return Node{Op: OpStrViewHashProbe, Col: col, Imm: int64(tableSlot), A: -1, B: -1, C: -1}
}

// JSONBHasKey returns a binary JSONB key-existence predicate node (bool, SQL NULL iff doc is NULL).
func JSONBHasKey(col uint8, keySlot int) Node {
	return Node{Op: OpJSONBHasKey, Col: col, Imm: int64(keySlot), A: -1, B: -1, C: -1}
}

// JSONBTypeOf returns a binary JSONB value-kind node (int64: 0=missing, 1=null, 2=bool, 3=number, 4=string, 5=array, 6=object; SQL NULL iff doc is NULL).
func JSONBTypeOf(col uint8, keySlot int) Node {
	return Node{Op: OpJSONBTypeOf, Col: col, Imm: int64(keySlot), A: -1, B: -1, C: -1}
}

// JSONBGetBool returns a binary JSONB boolean-extract node (int64 0/1; SQL NULL if doc is NULL or key missing/non-bool).
func JSONBGetBool(col uint8, keySlot int) Node {
	return Node{Op: OpJSONBGetBool, Col: col, Imm: int64(keySlot), A: -1, B: -1, C: -1}
}

// JSONBStrEq returns a binary JSONB string-equality predicate node (bool; SQL NULL if doc is NULL or key missing/non-string).
func JSONBStrEq(col uint8, keySlot, targetSlot int) Node {
	return Node{Op: OpJSONBStrEq, Col: col, Imm: int64(keySlot), Mask: uint64(targetSlot), A: -1, B: -1, C: -1}
}

// JSONBStrPrefix returns a binary JSONB string-prefix predicate node (bool; SQL NULL if doc is NULL or key missing/non-string).
func JSONBStrPrefix(col uint8, keySlot, targetSlot int) Node {
	return Node{Op: OpJSONBStrPrefix, Col: col, Imm: int64(keySlot), Mask: uint64(targetSlot), A: -1, B: -1, C: -1}
}

// strViewHash64 computes the canonical 64-bit hash used identically by
// BuildStrProbeTable, EvalInterpreted, ARM64, and AMD64 OpStrViewHashProbe:
//   - Len <= 12: HashMix64(packedLenPfx ^ HashMix64(tail))
//   - Len >  12: HashMix64(packedLenPfx ^ HashMix64(BE64(s[len-8:len])))
func strViewHash64(v StringView16, arena []byte) (uint64, bool) {
	packed := (uint64(v.Prefix) << 32) | uint64(v.Len)
	if v.Len <= StringView16MaxInline {
		return HashMix64(packed ^ HashMix64(v.Tail)), true
	}
	aLen := uint64(len(arena))
	if v.Tail > aLen || uint64(v.Len) > aLen-v.Tail {
		return 0, false
	}
	end := v.Tail + uint64(v.Len)
	tail8 := binary.BigEndian.Uint64(arena[end-8 : end])
	return HashMix64(packed ^ HashMix64(tail8)), true
}

// BuildStrProbeTable builds a read-only power-of-2 open-addressed hash table
// (load factor <= 0.5) over strs matching OpStrViewHashProbe bit-for-bit.
// Duplicate entries are deduplicated. Empty input returns a zero StrProbeTable.
func BuildStrProbeTable(strs [][]byte) StrProbeTable {
	var tbl StrProbeTable
	BuildStrProbeTableInto(&tbl, strs)
	return tbl
}

func resetStrProbeTable(dst *StrProbeTable, count int) (keys []StringView16, occupied []uint64, mask uint64) {
	want := count * 2
	capPow2 := 1
	for capPow2 < want {
		capPow2 <<= 1
	}
	if cap(dst.Keys) < capPow2 {
		dst.Keys = make([]StringView16, capPow2)
	}
	keys = dst.Keys[:capPow2]
	occWords := (capPow2 + 63) >> 6
	if cap(dst.Occupied) < occWords {
		dst.Occupied = make([]uint64, occWords)
	}
	occupied = dst.Occupied[:occWords]
	clear(occupied)
	dst.Arena = dst.Arena[:0]
	dst.Keys = keys
	dst.Occupied = occupied
	return keys, occupied, uint64(capPow2 - 1)
}

// BuildStrProbeTableInto rebuilds dst as a read-only power-of-2 open-addressed
// hash table (load factor <= 0.5) matching BuildStrProbeTable bit-for-bit while
// reusing dst.Keys, dst.Arena, and dst.Occupied capacities (0 allocs/op warm).
func BuildStrProbeTableInto(dst *StrProbeTable, strs [][]byte) {
	if len(strs) == 0 {
		dst.Keys = dst.Keys[:0]
		dst.Arena = dst.Arena[:0]
		dst.Occupied = dst.Occupied[:0]
		return
	}
	keys, occupied, mask := resetStrProbeTable(dst, len(strs))
	arena := dst.Arena
	for _, s := range strs {
		var sv StringView16
		sv.Len = uint32(len(s))
		pfx, tail := encodeStringView16PrefixTail(s)
		sv.Prefix = pfx
		if len(s) <= StringView16MaxInline {
			sv.Tail = tail
		} else {
			sv.Tail = uint64(len(arena))
			arena = append(arena, s...)
		}
		h, ok := strViewHash64(sv, arena)
		if !ok {
			continue
		}
		slot := h & mask
		for {
			w := slot >> 6
			bit := uint64(1) << (slot & 63)
			if (occupied[w] & bit) == 0 {
				occupied[w] |= bit
				keys[slot] = sv
				break
			}
			cur := keys[slot]
			if cur.Len == sv.Len && cur.Prefix == sv.Prefix {
				if sv.Len <= StringView16MaxInline {
					if cur.Tail == sv.Tail {
						break
					}
				} else if string(arena[cur.Tail:cur.Tail+uint64(cur.Len)]) == string(s) {
					break
				}
			}
			slot = (slot + 1) & mask
		}
	}
	dst.Arena = arena
}

// BuildStrProbeTableStringsInto rebuilds dst from string slices with zero heap
// allocations once dst has sufficient capacity, matching BuildStrProbeTable bit-for-bit.
func BuildStrProbeTableStringsInto(dst *StrProbeTable, strs []string) {
	if len(strs) == 0 {
		dst.Keys = dst.Keys[:0]
		dst.Arena = dst.Arena[:0]
		dst.Occupied = dst.Occupied[:0]
		return
	}
	keys, occupied, mask := resetStrProbeTable(dst, len(strs))
	arena := dst.Arena
	for _, s := range strs {
		var sv StringView16
		sv.Len = uint32(len(s))
		pfx, tail := encodeStringView16PrefixTailString(s)
		sv.Prefix = pfx
		if len(s) <= StringView16MaxInline {
			sv.Tail = tail
		} else {
			sv.Tail = uint64(len(arena))
			arena = append(arena, s...)
		}
		h, ok := strViewHash64(sv, arena)
		if !ok {
			continue
		}
		slot := h & mask
		for {
			w := slot >> 6
			bit := uint64(1) << (slot & 63)
			if (occupied[w] & bit) == 0 {
				occupied[w] |= bit
				keys[slot] = sv
				break
			}
			cur := keys[slot]
			if cur.Len == sv.Len && cur.Prefix == sv.Prefix {
				if sv.Len <= StringView16MaxInline {
					if cur.Tail == sv.Tail {
						break
					}
				} else if string(arena[cur.Tail:cur.Tail+uint64(cur.Len)]) == s {
					break
				}
			}
			slot = (slot + 1) & mask
		}
	}
	dst.Arena = arena
}

// BuildBlockedBloom builds a cache-line-aligned blocked Bloom filter (8 uint32 words
// per block, 4 probes per key, power-of-2 block count) matching OpBloomProbe exactly.
func BuildBlockedBloom(keys []int64) (blocks []uint32, blockMask uint32) {
	if len(keys) == 0 {
		return nil, 0
	}
	wantBits := len(keys) * 16
	wantBlocks := max((wantBits+255)/256, 1)
	numBlocks := 1
	for numBlocks < wantBlocks {
		numBlocks <<= 1
	}
	blocks = make([]uint32, numBlocks*8)
	blockMask = uint32(numBlocks - 1)
	for _, k := range keys {
		h := HashMix64(uint64(k))
		base := uint64(uint32(h)&blockMask) << 3
		h2 := uint32(h >> 32)
		for p := range uint(4) {
			w := uint64((h2 >> (p * 3)) & 7)
			b := (h2 >> (12 + p*5)) & 31
			blocks[base+w] |= uint32(1) << b
		}
	}
	return blocks, blockMask
}

// BuildHashProbeTable constructs a power-of-2 open-addressed read-only hash table
// (load factor <= 0.5) suitable for EvalInput.ProbeKeys / ProbeVals / ProbeOccupied.
// When vals is nil, probeVals is returned nil (semi-join / OpHashProbeExists only).
// Duplicate keys keep their first inserted payload.
func BuildHashProbeTable(keys, vals []int64) (probeKeys, probeVals []int64, occupied []uint64) {
	if len(keys) == 0 {
		return nil, nil, nil
	}
	want := len(keys) * 2
	capPow2 := 1
	for capPow2 < want {
		capPow2 <<= 1
	}
	mask := uint64(capPow2 - 1)
	probeKeys = make([]int64, capPow2)
	if vals != nil {
		probeVals = make([]int64, capPow2)
	}
	occupied = make([]uint64, (capPow2+63)>>6)
	for i, k := range keys {
		slot := HashMix64(uint64(k)) & mask
		for {
			w := slot >> 6
			bit := uint64(1) << (slot & 63)
			if (occupied[w] & bit) == 0 {
				occupied[w] |= bit
				probeKeys[slot] = k
				if vals != nil && i < len(vals) {
					probeVals[slot] = vals[i]
				}
				break
			}
			if probeKeys[slot] == k {
				break
			}
			slot = (slot + 1) & mask
		}
	}
	return probeKeys, probeVals, occupied
}

// HashMix64 computes the canonical bijective SplitMix64 hash mix matching OpHashMix64.
func HashMix64(x uint64) uint64 {
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return x
}

// EncodePrefixBE packs up to the first 8 bytes of s into a big-endian uint64
// (stored as int64) for exact unsigned lexicographical prefix comparison.
func EncodePrefixBE(s string) int64 {
	var b [8]byte
	copy(b[:], s)
	return int64(binary.BigEndian.Uint64(b[:]))
}

// F64ToI64Trunc converts x to int64 by truncating toward zero with Go/PG-safe
// saturation: NaN -> 0, x >= 2^63 -> MaxInt64, x <= -2^63 -> MinInt64.
// Matches ARM64 FCVTZS and guarded AMD64 VCVTTSD2SI bit-for-bit.
func F64ToI64Trunc(x float64) int64 {
	if math.IsNaN(x) {
		return 0
	}
	if x >= 9223372036854775808.0 {
		return math.MaxInt64
	}
	if x <= -9223372036854775808.0 {
		return math.MinInt64
	}
	return int64(x)
}
