package sqlfunc

import (
	"encoding/binary"
	"unicode/utf8"
)

// latinUnaccentTable maps Unicode code points U+00C0..U+017F (Latin-1
// Supplement letters + Latin Extended-A) to 1 or 2 ASCII replacement bytes.
// Entry {0, 0} means leave the original UTF-8 bytes unchanged (e.g. '×', '÷').
var latinUnaccentTable = [0x0180 - 0x00C0][2]byte{
	// U+00C0..U+00CF: ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏ
	{'A', 0}, {'A', 0}, {'A', 0}, {'A', 0}, {'A', 0}, {'A', 0}, {'A', 'E'}, {'C', 0},
	{'E', 0}, {'E', 0}, {'E', 0}, {'E', 0}, {'I', 0}, {'I', 0}, {'I', 0}, {'I', 0},
	// U+00D0..U+00DF: ÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞß
	{'D', 0}, {'N', 0}, {'O', 0}, {'O', 0}, {'O', 0}, {'O', 0}, {'O', 0}, {0, 0},
	{'O', 0}, {'U', 0}, {'U', 0}, {'U', 0}, {'U', 0}, {'Y', 0}, {'T', 'H'}, {'s', 's'},
	// U+00E0..U+00EF: àáâãäåæçèéêëìíîï
	{'a', 0}, {'a', 0}, {'a', 0}, {'a', 0}, {'a', 0}, {'a', 0}, {'a', 'e'}, {'c', 0},
	{'e', 0}, {'e', 0}, {'e', 0}, {'e', 0}, {'i', 0}, {'i', 0}, {'i', 0}, {'i', 0},
	// U+00F0..U+00FF: ðñòóôõö÷øùúûüýþÿ
	{'d', 0}, {'n', 0}, {'o', 0}, {'o', 0}, {'o', 0}, {'o', 0}, {'o', 0}, {0, 0},
	{'o', 0}, {'u', 0}, {'u', 0}, {'u', 0}, {'u', 0}, {'y', 0}, {'t', 'h'}, {'y', 0},

	// U+0100..U+010F: ĀāĂăĄąĆćĈĉĊċČčĎď
	{'A', 0}, {'a', 0}, {'A', 0}, {'a', 0}, {'A', 0}, {'a', 0}, {'C', 0}, {'c', 0},
	{'C', 0}, {'c', 0}, {'C', 0}, {'c', 0}, {'C', 0}, {'c', 0}, {'D', 0}, {'d', 0},
	// U+0110..U+011F: ĐđĒēĔĕĖėĘęĚěĜĝĞğ
	{'D', 0}, {'d', 0}, {'E', 0}, {'e', 0}, {'E', 0}, {'e', 0}, {'E', 0}, {'e', 0},
	{'E', 0}, {'e', 0}, {'E', 0}, {'e', 0}, {'G', 0}, {'g', 0}, {'G', 0}, {'g', 0},
	// U+0120..U+012F: ĠġĢģĤĥĦħĨĩĪīĬĭĮį
	{'G', 0}, {'g', 0}, {'G', 0}, {'g', 0}, {'H', 0}, {'h', 0}, {'H', 0}, {'h', 0},
	{'I', 0}, {'i', 0}, {'I', 0}, {'i', 0}, {'I', 0}, {'i', 0}, {'I', 0}, {'i', 0},
	// U+0130..U+013F: İıĲĳĴĵĶķĸĹĺĻļĽľĿ
	{'I', 0}, {'i', 0}, {'I', 'J'}, {'i', 'j'}, {'J', 0}, {'j', 0}, {'K', 0}, {'k', 0},
	{'k', 0}, {'L', 0}, {'l', 0}, {'L', 0}, {'l', 0}, {'L', 0}, {'l', 0}, {'L', 0},
	// U+0140..U+014F: ŀŁłŃńŅņŇňŉŊŋŌōŎŏ
	{'l', 0}, {'L', 0}, {'l', 0}, {'N', 0}, {'n', 0}, {'N', 0}, {'n', 0}, {'N', 0},
	{'n', 0}, {'n', 0}, {'N', 0}, {'n', 0}, {'O', 0}, {'o', 0}, {'O', 0}, {'o', 0},
	// U+0150..U+015F: ŐőŒœŔŕŖŗŘřŚśŜŝŞş
	{'O', 0}, {'o', 0}, {'O', 'E'}, {'o', 'e'}, {'R', 0}, {'r', 0}, {'R', 0}, {'r', 0},
	{'R', 0}, {'r', 0}, {'S', 0}, {'s', 0}, {'S', 0}, {'s', 0}, {'S', 0}, {'s', 0},
	// U+0160..U+016F: ŠšŢţŤťŦŧŨũŪūŬŭŮů
	{'S', 0}, {'s', 0}, {'T', 0}, {'t', 0}, {'T', 0}, {'t', 0}, {'T', 0}, {'t', 0},
	{'U', 0}, {'u', 0}, {'U', 0}, {'u', 0}, {'U', 0}, {'u', 0}, {'U', 0}, {'u', 0},
	// U+0170..U+017F: ŰűŲųŴŵŶŷŸŹźŻżŽžſ
	{'U', 0}, {'u', 0}, {'U', 0}, {'u', 0}, {'W', 0}, {'w', 0}, {'Y', 0}, {'y', 0},
	{'Y', 0}, {'Z', 0}, {'z', 0}, {'Z', 0}, {'z', 0}, {'Z', 0}, {'z', 0}, {'s', 0},
}

// appendUnaccent removes accents and folds European/Portuguese Latin
// diacritics and ligatures from src directly into dst with 0 B/op, 0 allocs/op.
// Pure ASCII input takes a SWAR-accelerated bulk-copy fast path.
func appendUnaccent(dst, src []byte) []byte {
	firstNonASCII := -1
	i := 0
	for ; i+8 <= len(src); i += 8 {
		if binary.LittleEndian.Uint64(src[i:i+8])&0x8080808080808080 != 0 {
			for j := i; j < i+8; j++ {
				if src[j] >= utf8.RuneSelf {
					firstNonASCII = j
					break
				}
			}
			break
		}
	}
	if firstNonASCII < 0 {
		for ; i < len(src); i++ {
			if src[i] >= utf8.RuneSelf {
				firstNonASCII = i
				break
			}
		}
	}
	if firstNonASCII < 0 {
		return append(dst, src...)
	}
	dst = append(dst, src[:firstNonASCII]...)

	i = firstNonASCII
	n := len(src)
	for i < n {
		if src[i] < utf8.RuneSelf {
			start := i
			i++
			for i < n && src[i] < utf8.RuneSelf {
				i++
			}
			dst = append(dst, src[start:i]...)
			continue
		}
		r, size := utf8.DecodeRune(src[i:])
		if r >= 0x00C0 && r < 0x0180 {
			entry := latinUnaccentTable[r-0x00C0]
			if entry[0] != 0 {
				dst = append(dst, entry[0])
				if entry[1] != 0 {
					dst = append(dst, entry[1])
				}
				i += size
				continue
			}
		} else if r >= 0x0300 && r <= 0x036F {
			// Unicode Combining Diacritical Marks (NFD decomposed input): strip.
			i += size
			continue
		} else if folded := unaccentExtendedRune(r); folded != "" {
			dst = append(dst, folded...)
			i += size
			continue
		}
		dst = append(dst, src[i:i+size]...)
		i += size
	}
	return dst
}

func unaccentExtendedRune(r rune) string {
	switch r {
	case 0x0218:
		return "S"
	case 0x0219:
		return "s"
	case 0x021A:
		return "T"
	case 0x021B:
		return "t"
	case 0x01CD:
		return "A"
	case 0x01CE:
		return "a"
	case 0x01CF:
		return "I"
	case 0x01D0:
		return "i"
	case 0x01D1:
		return "O"
	case 0x01D2:
		return "o"
	case 0x01D3:
		return "U"
	case 0x01D4:
		return "u"
	case 0x1E9E:
		return "SS"
	case 0xFB00:
		return "ff"
	case 0xFB01:
		return "fi"
	case 0xFB02:
		return "fl"
	case 0xFB03:
		return "ffi"
	case 0xFB04:
		return "ffl"
	default:
		return ""
	}
}
