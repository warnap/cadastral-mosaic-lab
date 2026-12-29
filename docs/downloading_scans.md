# Downloading scans from the archive

The pipeline runs on scans of cadastral maps published by the Polish
State Archives on [szukajwarchiwach.gov.pl](https://www.szukajwarchiwach.gov.pl/).
This repository does not contain the scans; each user downloads them
for their own research.

> **Download by hand only.** Do not download scans automatically: no
> scrapers, scripts or headless browsers. The portal protects itself
> against automated clients, and this project neither includes nor
> accepts code that downloads from it or works around that protection.
> Use the portal in a web browser, the way it is meant to be used, and
> follow its terms of use. If you need many units, ask the archive for
> access instead.

## 1. Find the unit

Each village's map is one archival unit with a reference code made of
archive / fonds / series / unit. The Galician cadastral maps held in
Przemyśl are in fonds `56/126/0` ("Archiwum Geodezyjne"); for example,
the map of Bartne (1850) is unit `56/126/0/-/31M`.

1. Open [szukajwarchiwach.gov.pl](https://www.szukajwarchiwach.gov.pl/)
   in a browser.
2. Search for the village name (the German title is often used, e.g.
   "Dorf Bartne"), optionally limited to maps and to digitised material.
3. Open the unit whose reference code matches and check that it has
   scans.

## 2. Download its scans

Use the portal's own download option on the unit's scans (scan by scan,
or the whole unit at once where the portal offers it).

- Keep the original file names. They look like
  `56_126_0_-_0031M_4_33423736.jpg`: the reference code, then the scan
  number (`4`), then the portal's identifier. The pipeline reads the scan
  number from the second-to-last part of the name, and layout files refer
  to scans by that number.
- Download every scan of the unit, including flaps and archive cards
  (white pages are recognised and skipped).
- Check that no scan number is missing.

## 3. Put them in the working directory

Pack the JPEG files (no subfolders) into a ZIP named after the village,
the same name the layout file uses as `directory`, and place it in
`workdir/`:

```bash
cd ~/Downloads/bartne-scans
zip ../Bartne.zip *.jpg
mv ../Bartne.zip /path/to/cadastral-mosaic-lab/workdir/
unzip -l /path/to/cadastral-mosaic-lab/workdir/Bartne.zip   # check
```

The archive is unpacked into `workdir/scans/Bartne/` the first time it
is used (again whenever the ZIP is newer). Then run the pipeline, e.g.
`examples/04_archive_pipeline.ipynb` with `ARCHIVE = "Bartne"`.

## 4. Credit the source

The scans remain the archive's publication. When you show results or
crops of them, name the archive and the reference code (for example
"Archiwum Państwowe w Przemyślu, 56/126/0/-/31M") and check the portal's
terms for reuse.
