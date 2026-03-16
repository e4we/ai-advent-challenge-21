package main

import (
	"strings"
	"testing"
)

func TestFixedChunker_BasicSplit(t *testing.T) {
	text := strings.Repeat("Слово ", 200) // ~1200 символов
	chunker := &FixedChunker{ChunkSize: 500, Overlap: 75}
	chunks := chunker.Chunk(text, "test.md")

	if len(chunks) < 3 {
		t.Fatalf("ожидалось >= 3 чанков, получено %d", len(chunks))
	}
	for i, c := range chunks {
		if c.Text == "" {
			t.Errorf("чанк %d пустой", i)
		}
		if len([]rune(c.Text)) > 550 {
			t.Errorf("чанк %d слишком большой: %d символов", i, len([]rune(c.Text)))
		}
		if c.Metadata.Strategy != "fixed" {
			t.Errorf("чанк %d: strategy=%q, ожидалось 'fixed'", i, c.Metadata.Strategy)
		}
	}
}

func TestFixedChunker_NoWordBreak(t *testing.T) {
	text := "aaa bbb ccc ddd eee fff"
	chunker := &FixedChunker{ChunkSize: 7, Overlap: 0}
	chunks := chunker.Chunk(text, "test.md")

	for i, c := range chunks {
		// Ни один чанк не должен начинаться или заканчиваться на половину слова
		trimmed := strings.TrimSpace(c.Text)
		if trimmed == "" {
			t.Errorf("чанк %d пустой", i)
			continue
		}
		// Проверяем что чанк содержит только целые слова
		words := strings.Fields(trimmed)
		for _, w := range words {
			if !strings.Contains(text, w) {
				t.Errorf("чанк %d содержит разорванное слово: %q", i, w)
			}
		}
	}
}

func TestFixedChunker_SectionDetection(t *testing.T) {
	text := `# Документ

## Секция A

Текст секции A. Это достаточно длинный текст чтобы занять место в чанке.

## Секция B

Текст секции B. Это тоже достаточно длинный текст для тестирования секций.`

	chunker := &FixedChunker{ChunkSize: 60, Overlap: 0}
	chunks := chunker.Chunk(text, "test.md")

	foundA := false
	foundB := false
	for _, c := range chunks {
		if c.Metadata.Section == "Секция A" {
			foundA = true
		}
		if c.Metadata.Section == "Секция B" {
			foundB = true
		}
	}

	if !foundA {
		t.Error("не найден чанк с Section='Секция A'")
	}
	if !foundB {
		t.Error("не найден чанк с Section='Секция B'")
	}
}

func TestStructuralChunker_SplitByHeaders(t *testing.T) {
	text := `# Документ

## Первая секция

Контент первой секции.

## Вторая секция

Контент второй секции.

## Третья секция

Контент третьей секции.`

	chunker := &StructuralChunker{MaxChunkSize: 1500}
	chunks := chunker.Chunk(text, "test.md")

	if len(chunks) < 3 {
		t.Fatalf("ожидалось >= 3 чанков, получено %d", len(chunks))
	}

	sections := make(map[string]bool)
	for _, c := range chunks {
		sections[c.Metadata.Section] = true
		if c.Metadata.Strategy != "structural" {
			t.Errorf("strategy=%q, ожидалось 'structural'", c.Metadata.Strategy)
		}
	}

	for _, expected := range []string{"Первая секция", "Вторая секция", "Третья секция"} {
		if !sections[expected] {
			t.Errorf("не найдена секция %q", expected)
		}
	}
}

func TestStructuralChunker_LargeSectionSplit(t *testing.T) {
	// Секция > MaxChunkSize
	largeContent := strings.Repeat("Абзац текста для тестирования.\n\n", 50)
	text := "## Большая секция\n\n" + largeContent

	chunker := &StructuralChunker{MaxChunkSize: 200}
	chunks := chunker.Chunk(text, "test.md")

	if len(chunks) < 2 {
		t.Fatalf("ожидалось >= 2 чанков при разбиении большой секции, получено %d", len(chunks))
	}

	for _, c := range chunks {
		if c.Metadata.Section != "Большая секция" {
			t.Errorf("Section=%q, ожидалось 'Большая секция'", c.Metadata.Section)
		}
	}
}

func TestStructuralChunker_IntroSection(t *testing.T) {
	text := `# Документ

Это введение документа. Оно достаточно длинное чтобы превысить порог в 50 символов и стать отдельным чанком.

## Первая секция

Контент.`

	chunker := &StructuralChunker{MaxChunkSize: 1500}
	chunks := chunker.Chunk(text, "test.md")

	foundIntro := false
	for _, c := range chunks {
		if c.Metadata.Section == "Введение" {
			foundIntro = true
			break
		}
	}

	if !foundIntro {
		t.Error("не найден чанк с Section='Введение'")
	}
}
