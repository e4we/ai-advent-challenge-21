.PHONY: build run-index run-search run-compare run-ask run-info test clean fmt vet

build:
	go build -o bin/rag .

run-index: build
	./bin/rag index

run-search: build
	./bin/rag search "$(Q)"

run-compare: build
	./bin/rag compare

run-ask: build
	./bin/rag ask "$(Q)"

run-info: build
	./bin/rag info

test:
	go test -v ./...

clean:
	rm -rf bin/ indexes/

fmt:
	go fmt ./...

vet:
	go vet ./...
