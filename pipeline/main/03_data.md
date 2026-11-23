## 3. Get the data: CERT release + official answer key
Sources are tried in this order:
1. Data already attached in `/kaggle/input`, as folders **or** `.tar.bz2` archives
2. **Official CMU KiltHub** (DOI 10.1184/R1/12841247), via its public API. Each archive is streamed and extracted while it downloads, into `/kaggle/tmp`
3. The Hugging Face mirror

Internet must be **ON**. The cell prints the free disk space and every large file as it is extracted.
