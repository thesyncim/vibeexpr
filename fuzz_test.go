package exprjit

import "testing"

// FuzzDecodeIRFrame verifies that arbitrary untrusted bytes passed to
// DecodeIRFrameInto never panic and always return a verified program or error.
func FuzzDecodeIRFrame(f *testing.F) {
	seedProg := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			ConstI64(42),
			Binary(OpGt, 0, 1),
			ColRef(1),
		},
		FilterNode: 2,
		ValueNode:  3,
		Sink:       SinkSumI64,
	}
	if frame, err := EncodeIRFrame(nil, seedProg); err == nil {
		f.Add(frame)
	}
	f.Add([]byte{})
	f.Add([]byte("VJIR\x01\x00\x00\x00"))
	f.Add([]byte{0xff, 0xfe, 0xfd, 0xfc})

	var nodes [MaxOps]Node
	f.Fuzz(func(t *testing.T, data []byte) {
		vp, err := DecodeIRFrameInto(data, nodes[:])
		if err != nil {
			return
		}
		if _, verr := VerifyIR(&vp.Program); verr != nil {
			t.Fatalf("DecodeIRFrameInto accepted invalid IR: %v", verr)
		}
	})
}
