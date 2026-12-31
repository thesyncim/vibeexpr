package exprjit

// splitSIMDPredicatePhases partitions an eligible filtered value-sink DAG into
// topological predicate nodes (required for p.FilterNode) and payload-only
// nodes (required only for p.ValueNode), enabling SIMD predicate-first late
// materialization with all-zero-mask block skips.
//
// Returns ok == true iff p has a FilterNode and ValueNode, uses a supported
// value sink, and has at least one payload-only column ref or expensive ALU op
// worth skipping when all lanes in a block fail the predicate.
// hasSharedNonConst is true if any payload node depends on a non-const node
// that also belongs to predNodes.
func splitSIMDPredicatePhases(p *Program) (predNodes, payloadNodes []int, hasSharedNonConst bool, ok bool) {
	if p == nil || p.FilterNode < 0 || p.ValueNode < 0 {
		return nil, nil, false, false
	}
	switch p.Sink {
	case SinkSumI64, SinkMinMaxSumCount, SinkSumF64, SinkMinMaxSumCountF64:
	default:
		return nil, nil, false, false
	}
	nodes := p.Nodes
	n := len(nodes)
	if p.FilterNode >= n || p.ValueNode >= n {
		return nil, nil, false, false
	}

	inPred := make([]bool, n)
	var markPred func(idx int)
	markPred = func(idx int) {
		if idx < 0 || idx >= n || inPred[idx] {
			return
		}
		inPred[idx] = true
		nd := nodes[idx]
		markPred(int(nd.A))
		markPred(int(nd.B))
		markPred(int(nd.C))
	}
	markPred(p.FilterNode)

	inVal := make([]bool, n)
	var markVal func(idx int)
	markVal = func(idx int) {
		if idx < 0 || idx >= n || inVal[idx] {
			return
		}
		inVal[idx] = true
		nd := nodes[idx]
		markVal(int(nd.A))
		markVal(int(nd.B))
		markVal(int(nd.C))
	}
	markVal(p.ValueNode)

	worthSkipping := false
	for i := range n {
		if inPred[i] {
			predNodes = append(predNodes, i)
		} else if inVal[i] {
			payloadNodes = append(payloadNodes, i)
			switch nodes[i].Op {
			case OpColRef, OpF64ColRef, OpMul, OpDivConst, OpModConst, OpF64Div, OpF64Sqrt:
				worthSkipping = true
			}
		}
	}
	if len(payloadNodes) == 0 || !worthSkipping {
		return nil, nil, false, false
	}

	isConstOp := func(op Op) bool {
		return op == OpConstI64 || op == OpParamI64 || op == OpF64Const || op == OpParamF64
	}
	for _, i := range payloadNodes {
		nd := nodes[i]
		for _, u := range [3]int32{nd.A, nd.B, nd.C} {
			if u >= 0 && int(u) < n && inPred[u] && !isConstOp(nodes[u].Op) {
				hasSharedNonConst = true
				break
			}
		}
		if hasSharedNonConst {
			break
		}
	}
	return predNodes, payloadNodes, hasSharedNonConst, true
}
