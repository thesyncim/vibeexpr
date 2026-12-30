package exprjit

// filterAndProbeEarlyExit marks OpBloomProbe and OpHashProbeSlotExists nodes
// that sit directly on an OpAnd-only conjunction spine rooted at p.FilterNode
// for action-on-true sinks. Under SQL three-valued logic, if any conjunct of
// FilterNode evaluates to FALSE or NULL, FilterNode can never evaluate to TRUE,
// so jumping directly to the next loop iteration is bit-for-bit exact and skips
// downstream probes, stores, and sink work.
func filterAndProbeEarlyExit(p *Program) [MaxOps]bool {
	var early [MaxOps]bool
	if p == nil || p.FilterNode < 0 || p.FilterNode >= len(p.Nodes) {
		return early
	}
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkSumF64, SinkMinMaxSumCountF64,
		SinkFilterIndices,
		SinkGroupCodeSum, SinkGroupMinMaxSumCount:
	default:
		// Never short-circuit SinkFilterBitmask or other sinks that must write per row.
		return early
	}
	var stack [MaxOps]int
	var seen [MaxOps]bool
	top := 0
	stack[top] = p.FilterNode
	top++
	for top > 0 {
		top--
		idx := stack[top]
		if idx < 0 || idx >= len(p.Nodes) || seen[idx] {
			continue
		}
		seen[idx] = true
		n := p.Nodes[idx]
		switch n.Op {
		case OpAnd:
			if n.A >= 0 && int(n.A) < len(p.Nodes) {
				stack[top] = int(n.A)
				top++
			}
			if n.B >= 0 && int(n.B) < len(p.Nodes) {
				stack[top] = int(n.B)
				top++
			}
		case OpBloomProbe, OpHashProbeSlotExists:
			early[idx] = true
		}
	}
	return early
}
