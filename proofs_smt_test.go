package exprjit

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestSMTOptimizerAndSemanticsProofs(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && (testing.Short() || !NativeJITSupported()) {
		t.Skip("skipping Z3 SMT suite under -short / nojit (run with REQUIRE_Z3=1 or full go test)")
	}
	if _, err := exec.LookPath("z3"); err != nil {
		if os.Getenv("REQUIRE_Z3") == "1" {
			t.Fatalf("z3 required (REQUIRE_Z3=1) but not found in PATH: %v", err)
		}
		t.Skip("z3 not installed")
	}

	cmd := exec.Command("bash", "proofs/verify.sh")
	out, err := cmd.CombinedOutput()
	text := string(out)
	t.Logf("proofs/verify.sh output:\n%s", text)
	if err != nil {
		t.Fatalf("proofs/verify.sh failed: %v", err)
	}
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "sat" || trimmed == "unknown" || trimmed == "timeout" {
			t.Fatalf("unexpected non-unsat result in output: %q", line)
		}
	}
	if !strings.Contains(text, "TOTAL:") {
		t.Fatalf("missing TOTAL summary line in proofs/verify.sh output")
	}
}
