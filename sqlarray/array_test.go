package sqlarray

import "testing"

func TestArrayKernels(t *testing.T) {
	jsonArr := []byte(`["alpha","beta",null,["gamma","delta"],"Constituição"]`)
	pgArr := []byte(`{alpha,"beta, gamma",NULL,{delta,epsilon},"Constituição"}`)

	got, err := AppendArrayToString(nil, jsonArr, []byte(", "), nil, false)
	if err != nil || string(got) != "alpha, beta, gamma, delta, Constituição" {
		t.Fatalf("AppendArrayToString(json) = (%q, %v)", got, err)
	}
	got, err = AppendArrayToString(nil, jsonArr, []byte("|"), []byte("N/A"), true)
	if err != nil || string(got) != "alpha|beta|N/A|gamma|delta|Constituição" {
		t.Fatalf("AppendArrayToString(json, nullStr) = (%q, %v)", got, err)
	}
	got, err = AppendArrayToString(nil, pgArr, []byte(", "), []byte("-"), true)
	if err != nil || string(got) != "alpha, beta, gamma, -, delta, epsilon, Constituição" {
		t.Fatalf("AppendArrayToString(pg) = (%q, %v)", got, err)
	}

	if n, err := CountArrayElements(jsonArr, true); err != nil || n != 5 {
		t.Fatalf("CountArrayElements(json, top) = (%d, %v)", n, err)
	}
	if n, err := CountArrayElements(jsonArr, false); err != nil || n != 6 {
		t.Fatalf("CountArrayElements(json, all) = (%d, %v)", n, err)
	}
	if n, err := CountArrayElements(pgArr, true); err != nil || n != 5 {
		t.Fatalf("CountArrayElements(pg, top) = (%d, %v)", n, err)
	}
	if n, err := CountArrayElements(pgArr, false); err != nil || n != 6 {
		t.Fatalf("CountArrayElements(pg, all) = (%d, %v)", n, err)
	}

	got, err = AppendStringToArray(nil, []byte("a,b,NULL,d"), []byte(","), []byte("NULL"), false, true)
	if err != nil || string(got) != `["a","b",null,"d"]` {
		t.Fatalf("AppendStringToArray = (%q, %v)", got, err)
	}
	got, err = AppendStringToArray(nil, []byte("aç"), nil, nil, true, false)
	if err != nil || string(got) != `["a","ç"]` {
		t.Fatalf("AppendStringToArray(nil delim) = (%q, %v)", got, err)
	}

	elem, found, err := AppendArrayElement(nil, jsonArr, 5)
	if err != nil || !found || string(elem) != "Constituição" {
		t.Fatalf("AppendArrayElement(5) = (%q, %v, %v)", elem, found, err)
	}
	if _, found, err := AppendArrayElement(nil, jsonArr, 3); err != nil || found {
		t.Fatalf("AppendArrayElement(null) = (%v, %v)", found, err)
	}
	if _, found, err := AppendArrayElement(nil, jsonArr, 4); err != nil || found {
		t.Fatalf("AppendArrayElement(nested) = (%v, %v)", found, err)
	}
	elem, found, err = AppendArrayElement(nil, pgArr, 2)
	if err != nil || !found || string(elem) != "beta, gamma" {
		t.Fatalf("AppendArrayElement(pg, 2) = (%q, %v, %v)", elem, found, err)
	}
}

func TestArrayZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("AllocsPerRun skipped under -race")
	}
	jsonArr := []byte(`["alpha","beta","gamma","delta","epsilon","Constituição"]`)
	pgArr := []byte(`{alpha,beta,"gamma delta","epsilon zeta","Constituição"}`)
	sep := []byte(", ")
	dst := make([]byte, 0, 256)
	if allocs := testing.AllocsPerRun(100, func() {
		var err error
		dst, err = AppendArrayToString(dst[:0], jsonArr, sep, nil, false)
		if err != nil {
			t.Fatal(err)
		}
		dst, err = AppendArrayToString(dst[:0], pgArr, sep, nil, false)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := CountArrayElements(jsonArr, true); err != nil {
			t.Fatal(err)
		}
		if _, _, err := AppendArrayElement(dst[:0], jsonArr, 3); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("sqlarray hot paths allocated %.2f/run", allocs)
	}
}
