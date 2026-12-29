package exprjit_test

import (
	"fmt"

	exprjit "github.com/thesyncim/vibeexpr"
)

func ExampleCodeCache_Compile() {
	cache := exprjit.NewCodeCache(1 << 20)
	defer cache.Close()

	// Filter rows where col0 > 20 and sum col1.
	prog := &exprjit.Program{
		NumCols: 2,
		Nodes: []exprjit.Node{
			exprjit.ColRef(0),
			exprjit.ConstI64(20),
			exprjit.Binary(exprjit.OpGt, 0, 1),
			exprjit.ColRef(1),
		},
		FilterNode: 2,
		ValueNode:  3,
		Sink:       exprjit.SinkSumI64,
	}

	cp, err := cache.Compile(prog)
	if err != nil {
		panic(err)
	}
	defer cp.Release()

	var in exprjit.EvalInput
	in.RowCount = 4
	in.Cols[0] = []int64{10, 25, 30, 5}
	in.Cols[1] = []int64{100, 200, 300, 400}

	var res exprjit.EvalResult
	if err := cp.Eval(&in, &res); err != nil {
		panic(err)
	}
	fmt.Printf("count=%d sum=%d\n", res.Count, res.Sum)
	// Output:
	// count=2 sum=500
}

func ExampleEncodeIRFrame() {
	prog := &exprjit.Program{
		NumCols: 1,
		Nodes: []exprjit.Node{
			exprjit.ColRef(0),
		},
		FilterNode: -1,
		ValueNode:  0,
		Sink:       exprjit.SinkSumI64,
	}

	frame, err := exprjit.EncodeIRFrame(nil, prog)
	if err != nil {
		panic(err)
	}
	var nodes [exprjit.MaxOps]exprjit.Node
	vp, err := exprjit.DecodeIRFrameInto(frame, nodes[:])
	if err != nil {
		panic(err)
	}
	fmt.Printf("sink=%d nodes=%d\n", vp.Program.Sink, len(vp.Program.Nodes))
	// Output:
	// sink=2 nodes=1
}
