package decisionmedia

import "encoding/base64"

// An attachment is tens of millions of characters, and a request reads each
// of them on its way to the model. These tests read 32 at a time, in words of
// eight: every step works on the eight bytes of a word at once and leaves its
// verdict on a byte in that byte's high bit.
const (
	everyByte = 0x0101010101010101
	highBits  = 0x8080808080808080
)

func word(text string) uint64 {
	_ = text[7]
	return uint64(text[0]) | uint64(text[1])<<8 | uint64(text[2])<<16 | uint64(text[3])<<24 |
		uint64(text[4])<<32 | uint64(text[5])<<40 | uint64(text[6])<<48 | uint64(text[7])<<56
}

// decodedSize is how many bytes a payload of base64 without line breaks
// decodes to, and whether it is valid. Only its last four characters can hold
// padding, and a strict decoder reads those.
func decodedSize(payload string) (int, bool) {
	if len(payload) == 0 || len(payload)%4 != 0 {
		return 0, false
	}
	body, last := payload[:len(payload)-4], payload[len(payload)-4:]
	var tail [3]byte
	n, err := base64.StdEncoding.Strict().Decode(tail[:], []byte(last))
	if err != nil || n == 0 || !base64Alphabet(body) {
		return 0, false
	}
	return len(body)/4*3 + n, true
}

// base64Alphabet reports whether text holds only base64's 64 characters.
func base64Alphabet(text string) bool {
	var valid uint64 = highBits
	for len(text) >= 32 {
		valid &= base64Word(word(text)) & base64Word(word(text[8:])) & base64Word(word(text[16:])) & base64Word(word(text[24:]))
		text = text[32:]
	}
	for index := range len(text) {
		if char := text[index]; (char|0x20 < 'a' || char|0x20 > 'z') && (char < '/' || char > '9') && char != '+' {
			return false
		}
	}
	return valid == highBits
}

// base64Word sets the high bit of each byte that is a base64 character. For a
// byte below 0x80, adding 0x80-low sets its high bit when it is at least low,
// without a carry into the next byte. A byte of 0x80 or more may carry, and
// fails the test of its own.
func base64Word(word uint64) uint64 {
	lower := word | 0x20*everyByte
	letter := (lower + (0x80-'a')*everyByte) &^ (lower + (0x7f-'z')*everyByte)
	digit := (word + (0x80-'/')*everyByte) &^ (word + (0x7f-'9')*everyByte) // '/' comes just before '0'
	plus := (word + (0x80-'+')*everyByte) &^ (word + (0x7f-'+')*everyByte)
	return (letter | digit | plus) &^ word
}

// PlainJSON reports whether text can stand in a JSON string as it is, which a
// data URL with base64 can. It says no to everything encoding/json escapes,
// and, to need one test less, to a few characters no data URL has.
func PlainJSON(text string) bool {
	var bad uint64
	for len(text) >= 32 {
		bad |= escapedWord(word(text)) | escapedWord(word(text[8:])) | escapedWord(word(text[16:])) | escapedWord(word(text[24:]))
		text = text[32:]
	}
	for index := range len(text) {
		if char := text[index]; char < '+' || char >= 0x80 || char|0x62 == 0x7e {
			return false
		}
	}
	return bad&highBits == 0
}

// escapedWord sets a high bit when a byte of the word is not plain: outside
// '+' to 0x7f, which leaves out control characters, '"' and '&', or one of
// the eight that 0x62 turns into 0x7e, '<', '>' and '\\' among them. A borrow
// reaches the next byte only from one that is not plain itself.
func escapedWord(word uint64) uint64 {
	marked := (word | 0x62*everyByte) ^ 0x7e*everyByte
	return word | (word-'+'*everyByte)&^word | (marked-everyByte)&^marked
}
