package main

import (
	"crypto/md5"
	"fmt"
	"regexp"
	"strings"
)

// Chunker — интерфейс для разбиения текста на чанки.
type Chunker interface {
	Chunk(text string, source string) []Chunk
	Name() string
}

// FixedChunker — скользящее окно фиксированного размера.
type FixedChunker struct {
	ChunkSize int
	Overlap   int
}

func (fc *FixedChunker) Name() string { return "fixed" }

func (fc *FixedChunker) Chunk(text string, source string) []Chunk {
	chunkSize := fc.ChunkSize
	if chunkSize == 0 {
		chunkSize = 500
	}
	overlap := fc.Overlap
	if overlap == 0 {
		overlap = 75
	}

	title := extractTitle(text, source)
	runes := []rune(text)
	totalLen := len(runes)
	step := chunkSize - overlap
	if step < 1 {
		step = 1
	}

	var chunks []Chunk
	index := 0

	for start := 0; start < totalLen; start += step {
		end := start + chunkSize
		if end > totalLen {
			end = totalLen
		}

		// Поиск границы слова: от end назад до 50 символов, если не нашли — вперёд до 50
		if end < totalLen {
			bestBreak := -1
			// Назад до 50 символов
			backLimit := end - 50
			if backLimit < start {
				backLimit = start
			}
			for i := end; i >= backLimit; i-- {
				ch := runes[i]
				if ch == ' ' || ch == '\n' || ch == '.' {
					bestBreak = i
					break
				}
			}
			// Если назад не нашли — ищем вперёд до 50 символов
			if bestBreak <= start {
				fwdLimit := end + 50
				if fwdLimit > totalLen {
					fwdLimit = totalLen
				}
				for i := end + 1; i < fwdLimit; i++ {
					ch := runes[i]
					if ch == ' ' || ch == '\n' || ch == '.' {
						bestBreak = i
						break
					}
				}
			}
			if bestBreak > start {
				end = bestBreak
			}
		}

		chunkText := strings.TrimSpace(string(runes[start:end]))
		if chunkText == "" {
			continue
		}

		section := findSection(runes, start)
		chunkID := makeChunkID(source, "fixed", index)

		chunks = append(chunks, Chunk{
			Text: chunkText,
			Metadata: ChunkMetadata{
				Source:     source,
				Title:      title,
				Section:    section,
				ChunkID:    chunkID,
				Strategy:   "fixed",
				CharCount:  len([]rune(chunkText)),
				ChunkIndex: index,
			},
		})
		index++

		if end >= totalLen {
			break
		}
	}
	return chunks
}

// StructuralChunker — разбиение по заголовкам ##/###.
type StructuralChunker struct {
	MaxChunkSize int
}

func (sc *StructuralChunker) Name() string { return "structural" }

var headerRegexp = regexp.MustCompile(`(?m)^#{2,3}\s+(.+)$`)

func (sc *StructuralChunker) Chunk(text string, source string) []Chunk {
	maxSize := sc.MaxChunkSize
	if maxSize == 0 {
		maxSize = 500
	}

	title := extractTitle(text, source)
	matches := headerRegexp.FindAllStringIndex(text, -1)

	type section struct {
		header  string
		content string
	}

	var sections []section

	if len(matches) == 0 {
		// Нет заголовков — весь текст как одна секция
		sections = append(sections, section{header: "Введение", content: strings.TrimSpace(text)})
	} else {
		// Текст перед первым заголовком
		intro := strings.TrimSpace(text[:matches[0][0]])
		if len([]rune(intro)) > 50 {
			sections = append(sections, section{header: "Введение", content: intro})
		}

		for i, loc := range matches {
			headerLine := text[loc[0]:loc[1]]
			headerText := strings.TrimSpace(headerRegexp.FindStringSubmatch(headerLine)[1])

			var contentEnd int
			if i+1 < len(matches) {
				contentEnd = matches[i+1][0]
			} else {
				contentEnd = len(text)
			}
			content := strings.TrimSpace(text[loc[1]:contentEnd])
			if content != "" {
				sections = append(sections, section{header: headerText, content: content})
			}
		}
	}

	var chunks []Chunk
	index := 0

	for _, sec := range sections {
		contentRunes := []rune(sec.content)
		if len(contentRunes) <= maxSize {
			chunkID := makeChunkID(source, "structural", index)
			chunks = append(chunks, Chunk{
				Text: sec.content,
				Metadata: ChunkMetadata{
					Source:     source,
					Title:      title,
					Section:    sec.header,
					ChunkID:    chunkID,
					Strategy:   "structural",
					CharCount:  len(contentRunes),
					ChunkIndex: index,
				},
			})
			index++
		} else {
			// Разбить по абзацам
			paragraphs := strings.Split(sec.content, "\n\n")
			var current strings.Builder
			for _, p := range paragraphs {
				p = strings.TrimSpace(p)
				if p == "" {
					continue
				}
				if current.Len() > 0 && len([]rune(current.String()))+len([]rune(p))+2 > maxSize {
					// Сохранить текущий чанк
					chunkText := strings.TrimSpace(current.String())
					if chunkText != "" {
						chunkID := makeChunkID(source, "structural", index)
						chunks = append(chunks, Chunk{
							Text: chunkText,
							Metadata: ChunkMetadata{
								Source:     source,
								Title:      title,
								Section:    sec.header,
								ChunkID:    chunkID,
								Strategy:   "structural",
								CharCount:  len([]rune(chunkText)),
								ChunkIndex: index,
							},
						})
						index++
					}
					current.Reset()
				}
				if current.Len() > 0 {
					current.WriteString("\n\n")
				}
				current.WriteString(p)
			}
			// Остаток
			if current.Len() > 0 {
				chunkText := strings.TrimSpace(current.String())
				if chunkText != "" {
					chunkID := makeChunkID(source, "structural", index)
					chunks = append(chunks, Chunk{
						Text: chunkText,
						Metadata: ChunkMetadata{
							Source:     source,
							Title:      title,
							Section:    sec.header,
							ChunkID:    chunkID,
							Strategy:   "structural",
							CharCount:  len([]rune(chunkText)),
							ChunkIndex: index,
						},
					})
					index++
				}
			}
		}
	}
	return chunks
}

// extractTitle возвращает первый # заголовок или имя файла без расширения.
func extractTitle(text, source string) string {
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "# ") && !strings.HasPrefix(line, "## ") {
			return strings.TrimSpace(strings.TrimPrefix(line, "# "))
		}
	}
	// Fallback: имя файла без расширения
	name := source
	if idx := strings.LastIndex(name, "."); idx >= 0 {
		name = name[:idx]
	}
	return name
}

// findSection находит ближайший ## или ### заголовок перед позицией pos.
func findSection(runes []rune, pos int) string {
	text := string(runes[:pos])
	lines := strings.Split(text, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if (strings.HasPrefix(line, "## ") || strings.HasPrefix(line, "### ")) &&
			!strings.HasPrefix(line, "#### ") {
			// Убрать # префикс
			trimmed := strings.TrimLeft(line, "#")
			return strings.TrimSpace(trimmed)
		}
	}
	return "Введение"
}

// makeChunkID возвращает первые 12 символов hex от MD5.
func makeChunkID(source, strategy string, index int) string {
	data := fmt.Sprintf("%s:%s:%d", source, strategy, index)
	hash := md5.Sum([]byte(data))
	return fmt.Sprintf("%x", hash)[:12]
}
