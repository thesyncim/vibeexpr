//go:build !nojit && (arm64 || amd64) && (unix || windows)

package exprjit

import "testing"

func TestBugHuntR3InsertLockedDropsOldRef(t *testing.T) {
	p := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), ConstI64(1), Binary(OpGt, 0, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	oldEntry := &execEntry{origVP: vp, vp: vp}
	oldEntry.refs.Store(2)
	newEntry := &execEntry{origVP: vp, vp: vp}
	newEntry.refs.Store(1)

	var sh codeCacheShard
	fp := p.Fingerprint()
	sh.insertLocked(fp, oldEntry)
	sh.insertLocked(fp, newEntry)
	if got := oldEntry.refs.Load(); got != 1 {
		t.Fatalf("expected oldEntry.refs decremented from 2 to 1, got %d", got)
	}
	// Self-replacement must not drop ref.
	sh.insertLocked(fp, newEntry)
	if got := newEntry.refs.Load(); got != 1 {
		t.Fatalf("expected self-replace to keep refs=1, got %d", got)
	}
}

func TestBugHuntR3CompileBatchSpecializedFallbackParity(t *testing.T) {
	pTopK := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkTopKI64,
	}
	cc := NewCodeCache(0)
	defer cc.Close()

	single, err := cc.Compile(pTopK)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer single.Release()
	batch, err := cc.CompileBatch(pTopK)
	if err != nil {
		t.Fatalf("CompileBatch: %v", err)
	}
	defer batch[0].Release()

	if single.IsNative() || batch[0].IsNative() {
		t.Fatalf("expected specialized fallback for SinkTopKI64")
	}
	if single.Info().SIMDRejectReason != batch[0].Info().SIMDRejectReason {
		t.Fatalf("SIMDRejectReason mismatch: single=%q batch=%q",
			single.Info().SIMDRejectReason, batch[0].Info().SIMDRejectReason)
	}
}
