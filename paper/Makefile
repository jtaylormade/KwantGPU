LATEX ?= pdflatex
BIBTEX ?= bibtex
MAIN = main

.PHONY: all clean check

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex refs.bib
	$(LATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	-$(BIBTEX) $(MAIN)
	$(LATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(LATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex

check: $(MAIN).pdf
	@if grep -q "^!" $(MAIN).log 2>/dev/null; then echo "LaTeX errors:"; grep "^!" $(MAIN).log; exit 1; fi
	@echo "OK: $(MAIN).pdf built with no LaTeX errors"

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).pdf
