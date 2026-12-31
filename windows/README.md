# Cohere Transcribe 2 auf Windows x64

Der Windows-Port läuft als Gufo-Extension-DLL auf Strix Halo. Er verwendet
Gufo `BfpGemm` über AMD XRT für den Encoder und die Cross-Attention-Projektion
sowie AVX-512 VNNI und BF16 für die CPU-Kernels. Der Checkpoint, die
Modellarchitektur und die Transkriptionsoptionen stammen aus Extension v0.2.0.

## Das Windows-Modul starten

1. Das offizielle **Gufo v0.45.0 Windows-x86-64-ZIP** vollständig entpacken.
   `gufo.exe`, die Laufzeitbibliotheken und `npu\bfpgemm` bleiben zusammen.
   Der SHA-256-Wert des ZIPs ist
   `1d8f2193460ba5c84a8084939678a6407b8c58aff5b09f45ad4773dcd93ebcec`.
2. Den mitgelieferten `extensions`-Ordner aus dem Cohere-Modulpaket an einen
   eigenen Ort entpacken. Er enthält das installierte Modul und den von Gufo
   verwendeten Quell- und Modell-Lock-Snapshot.
3. PowerShell 7 öffnen und die Pfade anpassen.

```powershell
$gufo = 'C:\Gufo-Cohere\gufo\gufo.exe'
$env:GUFO_EXTENSIONS_DIR = 'C:\Gufo-Cohere\extensions'
$env:GUFO_MODELS_DIR = 'C:\Gufo-Cohere\models'
& $gufo diagnose --section npu
& $gufo model install cohere-transcribe-2
& $gufo model verify cohere-transcribe-2
& $gufo transcribe --model cohere-transcribe-2 --audio '.\aufnahme.wav' --language de --clean
```

XRT kommt zur Laufzeit aus dem AMD-NPU-Treiber. Der Modell-Download verwendet
den HF-Commit `48365bd792a8542f8a833ee468c261106a9dc80d` und die SHA-256-Werte
aus [models.lock.json](../models.lock.json).
[Gufo v0.45.0](https://github.com/gufo-org/gufo/releases/tag/v0.45.0)

## HTTP-Dienst

```powershell
& .\Start-ASR.ps1 -Gufo $gufo -Store $env:GUFO_EXTENSIONS_DIR `
    -Models $env:GUFO_MODELS_DIR -Port 8091 -Clean `
    -PackedWeights 'C:\Gufo-Cohere\cache\NPU Gewichte.bin' -IdleSeconds 300
```

Der Dienst läuft im Vordergrund auf `127.0.0.1`. `Strg+C` im selben Terminal
beendet diesen Prozess. Ohne `-Clean` transkribiert das Modell auch Füllwörter
und Wiederholungen. Bei der ersten Verwendung von `-PackedWeights` legt
Gufo etwa 2,64 GB auf der SSD ab. Windows verwendet gepufferte, parallele
Reads mit 64-Bit-Offsets in NPU-sichtbaren Speicher. Nach dem Idle-Timeout
werden die beiden NPU-Arenen freigegeben und bei der nächsten Anfrage geladen.
Ohne `-PackedWeights` bleiben die Gewichte bis zum Prozessende im Speicher.

```powershell
curl.exe --fail-with-body http://127.0.0.1:8091/ready
curl.exe --fail-with-body http://127.0.0.1:8091/v1/audio/transcriptions `
    -F 'model=cohere-transcribe-2' -F 'language=de' -F 'file=@aufnahme.wav'
```

Für den NPU-Nachweis vor einer CLI-Transkription
`$env:GUFO_NPU_PROFILE = '1'` setzen und stderr umleiten. Erfolgreiche
NPU-Aufrufe erscheinen als `bfpgemm: ... npu ... us`. Danach die Variable
mit `Remove-Item Env:GUFO_NPU_PROFILE` entfernen. Das generische
`backend`-Feld von Gufo 0.45.0 meldet bei ASR `native-hip` auch für
den Cohere-Provider. Der Dispatch-Trace belegt den tatsächlich benutzten Pfad.

Zum Entfernen der Erweiterung im isolierten Store `& $gufo extension remove
cohere_transcribe` ausführen. `& $gufo model remove cohere-transcribe-2`
entfernt die Installation aus dem eingestellten Modellstore. Die
Packed-Datei kann nach dem Beenden des Dienstes separat gelöscht werden.

## DLL aus dem Quellcode installieren

Voraussetzungen sind Visual Studio 2022 Build Tools mit x64 C++ und Windows
SDK, CMake ≥ 3.29, Ninja, Git und TheRock 10.1.0 für gfx1151. Gufo-Checkout
und Host gehören zum Release v0.45.0. Der Checkout ist auf
`3b440f2445c2901626220821dc0f0ebb7b6a52c1` gepinnt. Der SHA-256-Wert
des TheRock-Archivs steht in Gufo `BUILD-WINDOWS.md`.

```powershell
git clone --branch v0.45.0 --depth 1 https://github.com/gufo-org/gufo.git C:\Gufo-Cohere\gufo-source
& .\windows\Install-ReleaseModule.ps1 -Gufo $gufo `
    -GufoSource C:\Gufo-Cohere\gufo-source -TheRock C:\Gufo-Cohere\therock `
    -Store $env:GUFO_EXTENSIONS_DIR -BuildKit C:\Gufo-Cohere\module-kit
```

Das Skript prüft den EXE-Hash, den Gufo-Quellstand und den Compiler. Es
erzeugt eine Importbibliothek aus den Exporten dieses Hosts und baut die
Erweiterung mit Gufo-eigener CMake-Discovery und Modulregistrierung. Die
Installation läuft über `gufo extension install` in den angegebenen Store.
Für einen erneuten Build einen frischen Store verwenden oder die alte
Extension im vorgesehenen Test-Store mit `extension remove` entfernen.
Für einen selbst gebauten Gufo-Host kann stattdessen das zu diesem Build
gehörende offizielle SDK verwendet werden.
[Windows-Buildanleitung von Gufo](https://github.com/gufo-org/gufo/blob/v0.45.0/BUILD-WINDOWS.md)

## Tests

Die Windows-Hosttests lassen sich auch mit einem Gufo-Quellbuild ausführen.
Die Pfade für TheRock, vcpkg und XRT gemäß der Gufo-Buildanleitung setzen.

```powershell
.\tools\windows\vs-env.cmd cmake --preset windows-cpu-test `
    -DGUFO_EXTENSIONS=cohere_transcribe `
    -DGUFO_EXTENSION_DIRS=C:/Gufo-Cohere/cohere-extension `
    -DXRT_DIR=C:/Gufo-Cohere/xrt/xrt_sdk/xrt/share/cmake/XRT
.\tools\windows\vs-env.cmd cmake --build --preset windows-cpu-test --target cohere_transcribe_test
.\tools\windows\vs-env.cmd ctest --preset windows-cpu-ci -R cohere_transcribe --output-on-failure --no-tests=error
```

Die Windows-Hardwareprüfung startet Gufo für jeden Betriebsmodus separat.
Sie verwendet den vorhandenen HTTP-Test, DE- und EN-Testdateien, 100
Anfragen in Folge sowie zehn per Prozessspeicher bestätigte Idle-Zyklen.
Sie schreibt HTTP-Latenzen, Working Set, Private Bytes, Handle-Anzahl und
CPU-Zeit je Messpunkt in das Ausgabeverzeichnis.

```powershell
python -X utf8 tests/windows_validation.py --gufo $gufo --store $env:GUFO_EXTENSIONS_DIR `
    --model cohere-transcribe-2 --de .\de.wav --en .\en.wav --output .\qualification
```

Mit `--fleurs <Ordner>` verwendet die Prüfung auch die Originalauswertung
in `tests/fleurs.py`. Der Ordner enthält `de_de` und `en_us` mit `test.tsv`
und dem entpackten Verzeichnis `test` aus `audio/test.tar.gz`.
Die Windows-Prüfung verwendete den FLEURS-Stand
`70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
[FLEURS-Datensatz](https://huggingface.co/datasets/google/fleurs)

`tests/windows_coexistence.py` führt mit denselben Pfadargumenten (ohne
`--en`) einen A/B-Test am vorhandenen lokalen Gufo-LLM-Gateway aus.
`--gateway-port` und `--alias` sind voreingestellt auf `8090` und `local-coder`.
Das Skript sendet zwei synthetische Prompts und protokolliert TTFT,
Ausgaberate, Cache-Tokens und DFlash-Akzeptanz.
