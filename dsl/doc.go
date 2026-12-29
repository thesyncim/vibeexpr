// Package dsl provides a high-level, typed, declarative Go query DSL that
// compiles directly into verified exprjit SSA DAG programs.
//
// All column names, parameter names, and expression types are resolved once
// during Compile into dense integer slots. After compilation, the DSL layer
// disappears completely: execution calls directly into exprjit using borrowed
// columnar slices with zero unsafe imports, zero reflection, zero maps, zero
// string lookups, and zero heap allocations on warm paths.
//
// Quick start:
//
//	age := dsl.Int64("age")
//	salary := dsl.Int64("salary")
//
//	plan, err := dsl.Where(age.Gt(20)).Sum(salary).Compile()
//	if err != nil {
//		return err
//	}
//	defer plan.Close()
//
//	res, err := plan.Eval(age.Bind(ages), salary.Bind(salaries))
package dsl
