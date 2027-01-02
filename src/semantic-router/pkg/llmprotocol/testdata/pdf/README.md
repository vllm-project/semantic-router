# Inline PDF page-tree fixtures

All documents contain only blank 72 × 72 point pages. They were created with
pypdf 6.21.4 and the page counts were checked with strict-mode PdfReader.

| File | Active pages | Construction |
| --- | ---: | --- |
| fresh_1.pdf | 1 | Fresh writer, one blank page |
| fresh_12.pdf | 12 | Fresh writer, 12 blank pages |
| fresh_80.pdf | 80 | Fresh writer, 80 blank pages |
| incremental_1.pdf | 1 | Incremental save of fresh_80.pdf after removing 79 pages |
| incremental_12.pdf | 12 | Incremental save of fresh_1.pdf after adding 11 pages |
| nested_resources_12.pdf | 12 | Fresh 12-page tree, with an empty inherited Resources/Font dictionary before Count |
| commented_objects_12.pdf | 12 | Fresh 12-page PDF with comments before the page tree and catalog dictionaries, regenerated xref offsets |
| detached_root_12.pdf | 12 | Fresh 12-page tree with an unused, later Pages dictionary |

The incremental files retain the original objects and cross-reference history,
so the old and active page counts are both present. The detached dictionary is
not referenced by the document catalog.
