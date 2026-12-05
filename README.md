## Instalare pas cu pas în română — Windows 10/11

Acesta este repository-ul **devsnit/deep-live-cam**, bazat pe [hacksider/Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam), cu modificări pentru CUDA, captură live și interfață. Tutorialul de mai jos este pentru această versiune, pe Windows 64-bit. Documentația originală în engleză este păstrată mai jos; unele instrucțiuni vechi despre CUDA și modele nu se mai aplică acestei versiuni.

### 1. Instalează programele necesare

- **Python 3.11, 64-bit**, de pe [python.org](https://www.python.org/downloads/windows/). În instalator bifează **Add python.exe to PATH** și păstrează componentele **pip**, **Tcl/Tk** și **Python Launcher**.
- **Git pentru Windows**, de pe [git-scm.com](https://git-scm.com/downloads/win).
- **FFmpeg**, pornind de la [pagina oficială de descărcare](https://ffmpeg.org/download.html). Alege un build pentru Windows, dezarhivează-l și adaugă folderul său `bin` în variabila de mediu `Path` a utilizatorului.
- **Microsoft Visual C++ Redistributable x64**, conform [instrucțiunilor Microsoft](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
- **Visual Studio Build Tools**, de pe [pagina Microsoft](https://visualstudio.microsoft.com/visual-cpp-build-tools/), cu **Desktop development with C++**, compilatorul MSVC și Windows SDK. Acestea pot fi necesare la compilarea pachetului `insightface`.

Deschide o fereastră nouă de **PowerShell** după instalare și verifică:

```powershell
py -3.11 --version
git --version
ffmpeg -version
```

Pentru modul live ai nevoie și de o cameră web. Pentru accelerare NVIDIA urmează pasul 5; pentru CPU sau DirectML vezi alternativele de la pasul 7.

### 2. Descarcă proiectul de pe contul nostru

În PowerShell, deschis în folderul în care vrei să păstrezi proiectul:

```powershell
git clone https://github.com/devsnit/deep-live-cam.git
cd deep-live-cam
```

Dacă ai deja proiectul clonat și configurat cu acest repository ca `origin`, intră în folderul lui. Pentru actualizare poți folosi `git pull --ff-only`, după ce ai salvat eventualele modificări locale.

### 3. Creează mediul Python și instalează dependențele

Rulează comenzile din folderul care conține `run.py`:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip check
```

Folosim direct Python din `venv`, deci nu trebuie să activezi mediul și nici să schimbi politica PowerShell de executare a scripturilor. Așteaptă terminarea instalării; dacă apare o eroare, rezolv-o înainte de pornire. `pip check` ar trebui să raporteze `No broken requirements found.`

### 4. Descarcă modelele

Folderul `models` și fișierele mari de model **nu sunt incluse în repository**. Creează folderul și descarcă modelul pentru CUDA:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri "https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx" -OutFile "models\inswapper_128_fp16.onnx"
```

Pentru prima pornire CUDA, structura minimă este:

```text
deep-live-cam/
  models/
    inswapper_128_fp16.onnx
  venv/
  requirements.txt
  run.py
```

**CPU și DirectML:** codul acestei versiuni încarcă `models/inswapper_128.onnx` pentru aceste moduri. Ai nevoie și de modelul original cu acest nume, din sursa/distribuția InsightFace pe care o folosești, respectând condițiile modelului. Păstrează și fișierul FP16: verificarea inițială a aplicației îl cere. Nu redenumi modelul FP16 pentru a-l prezenta drept varianta originală.

**Îmbunătățirea feței este opțională:** procesorul `face_enhancer` din această versiune cere exact `models/gfpgan-1024.onnx`. Fișierul `GFPGANv1.4.onnx` din tutorialul original nu este un înlocuitor garantat. Lasă îmbunătățirea dezactivată la primul test dacă nu ai modelul compatibil. Alte opțiuni de îmbunătățire pot cere propriile modele.

La prima utilizare, InsightFace poate descărca suplimentar modele pentru detectarea fețelor. Păstrează conexiunea la internet și așteaptă terminarea descărcărilor.

### 5. Configurează NVIDIA / CUDA

`requirements.txt` fixează **onnxruntime-gpu==1.24.4**. Pentru acest pachet folosește **CUDA Toolkit 12.8** și **cuDNN 9 pentru CUDA 12**. Compatibilitatea este descrisă în [documentația oficială ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).

1. Instalează un driver NVIDIA compatibil cu placa ta și cu versiunea CUDA aleasă.
2. Instalează [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive).
3. Instalează [cuDNN 9](https://developer.nvidia.com/cudnn-downloads), alegând varianta pentru CUDA 12.
4. În **Environment Variables → Path**, adaugă folderul `bin` al CUDA și folderul care conține efectiv `cudnn64_9.dll`. Dacă distribuția cuDNN are subfoldere, folosește folderul cu DLL-urile, nu rădăcina arhivei.
5. Închide și redeschide PowerShell.

Dacă ai mai multe versiuni CUDA, poți indica versiunea dorită doar pentru fereastra PowerShell curentă:

```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:DEEP_LIVE_CAM_CUDA_BIN = "$env:CUDA_PATH\bin"
```

Dacă DLL-urile cuDNN sunt într-un folder separat, setează și `DEEP_LIVE_CAM_CUDNN_BIN` la calea reală a acelui folder înainte de pornire.

**CUDA 13 instalat singur nu înlocuiește CUDA 12 pentru pachetul fixat în acest proiect.** Pentru tutorialul de față, instalează CUDA 12.8 alături de el. Nu instala automat cea mai nouă versiune `onnxruntime-gpu`: versiunile noi pot avea alte cerințe CUDA. Nu este necesar PyTorch pentru procesorul GFPGAN ONNX din această versiune.

Verifică încărcarea efectivă a modelului pe GPU:

```powershell
.\venv\Scripts\python.exe scripts\check_cuda_ort.py
```

În rezultatul `inswapper session.get_providers()`, primul provider trebuie să fie **CUDAExecutionProvider**. Faptul că acesta apare doar la `get_available_providers()` nu confirmă că modelul rulează efectiv pe GPU. Dacă apare primul `CPUExecutionProvider`, verifică DLL-urile CUDA/cuDNN și mesajele de eroare.

### 6. Pornește aplicația și camera

Pentru prima încercare, folosește captura 720p:

```powershell
.\run_live_cuda.bat
```

Echivalentul explicit este:

```powershell
.\venv\Scripts\python.exe run.py --execution-provider cuda --live-width 1280 --live-height 720
```

În interfață, selectează imaginea sursă cu fața, alege camera și apasă **Live**. La primul test lasă îmbunătățirea feței dezactivată. Prima pornire poate dura mai mult din cauza descărcării și încărcării modelelor.

Pentru o cameră care suportă 4K:

```powershell
.\run_live_4k_cuda.bat
```

4K solicită mai mult camera, conexiunea USB și calculatorul; nu garantează procesare la 30 FPS. Dacă imaginea se mișcă greu, încearcă presetul rapid:

```powershell
.\venv\Scripts\python.exe run.py --execution-provider cuda --live-fast
```

### 7. Alternative: CPU și DirectML

**CPU, fără CUDA:** după instalarea dependențelor și a modelelor necesare de la pasul 4:

```powershell
.\venv\Scripts\python.exe run.py --execution-provider cpu --live-fast
```

Procesarea pe CPU poate fi prea lentă pentru un live fluid.

**DirectML, pe o placă video compatibilă DirectX 12:** instalează varianta ONNX Runtime pentru DirectML în locul celei CUDA, în același `venv`:

```powershell
.\venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
.\venv\Scripts\python.exe -m pip install onnxruntime-directml
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe run.py --execution-provider dml --live-fast
```

Opțiunea CLI a acestui proiect este **`dml`**. Vezi și [cerințele oficiale DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html#requirements). Ai nevoie de `inswapper_128.onnx`, conform pasului 4. Evită instalarea simultană a mai multor variante ONNX Runtime, deoarece folosesc același modul Python.

Pentru revenire la CUDA:

```powershell
.\venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-directml onnxruntime-gpu
.\venv\Scripts\python.exe -m pip install onnxruntime-gpu==1.24.4
.\venv\Scripts\python.exe scripts\check_cuda_ort.py
```

### Probleme frecvente

| Problemă | Ce verifici |
| --- | --- |
| `py`, `git` sau `ffmpeg` nu este recunoscut | Instalarea și variabila `Path`; deschide un terminal nou. |
| Eroare la construirea `insightface` / lipsă Microsoft Visual C++ | Instalează Build Tools cu MSVC, Windows SDK și componenta C++ de la pasul 1, apoi repetă instalarea dependențelor. |
| `No matching distribution found` | Folosește Python 3.11 64-bit, actualizează pip și verifică numele/versiunea pachetului raportat. |
| Lipsește `cublasLt64_12.dll` sau `cudnn64_9.dll` | Verifică CUDA 12.8, cuDNN 9 pentru CUDA 12 și folderele DLL din `Path`. |
| Model lipsă | Verifică numele exact, extensia și folderul `models`; nu salva o pagină HTML în locul fișierului ONNX. |
| Camera nu pornește | Permite accesul aplicațiilor desktop la cameră în setările Windows și închide alte aplicații care o folosesc. |
| FPS mic | Verifică providerul activ cu scriptul de diagnostic, încearcă `--live-fast` și dezactivează îmbunătățirea feței. |

Acest ghid descrie instalarea conform codului și dependențelor din repository; nu reprezintă o instalare verificată pe fiecare configurație hardware. Folderul `venv`, modelele și setările locale sunt excluse prin `.gitignore` și trebuie refăcute pe un calculator nou.

---

## Documentația originală / Original documentation

<h1 align="center">Deep-Live-Cam 2.1</h1>

<p align="center">
  Real-time face swap and video deepfake with a single click and only a single image.
</p>

<p align="center">
<a href="https://trendshift.io/repositories/11395" target="_blank"><img src="https://trendshift.io/api/badge/repositories/11395" alt="hacksider%2FDeep-Live-Cam | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center">
  <img src="media/demo.gif" alt="Demo GIF" width="800">
</p>

##  Disclaimer

This deepfake software is designed to be a productive tool for the AI-generated media industry. It can assist artists in animating custom characters, creating engaging content, and even using models for clothing design.

We are aware of the potential for unethical applications and are committed to preventative measures. A built-in check prevents the program from processing inappropriate media (nudity, graphic content, sensitive material like war footage, etc.). We will continue to develop this project responsibly, adhering to the law and ethics. We may shut down the project or add watermarks if legally required.

- Ethical Use: Users are expected to use this software responsibly and legally. If using a real person's face, obtain their consent and clearly label any output as a deepfake when sharing online.

- Content Restrictions: The software includes built-in checks to prevent processing inappropriate media, such as nudity, graphic content, or sensitive material.

- Legal Compliance: We adhere to all relevant laws and ethical guidelines. If legally required, we may shut down the project or add watermarks to the output.

- User Responsibility: We are not responsible for end-user actions. Users must ensure their use of the software aligns with ethical standards and legal requirements.

By using this software, you agree to these terms and commit to using it in a manner that respects the rights and dignity of others.

Users are expected to use this software responsibly and legally. If using a real person's face, obtain their consent and clearly label any output as a deepfake when sharing online. We are not responsible for end-user actions.

## Exclusive v2.7 beta Quick Start - Pre-built (Windows/Mac Silicon/CPU)

  <a href="https://deeplivecam.net/index.php/quickstart"> <img src="media/Download.png" width="285" height="77" />

##### This is the fastest build you can get if you have a discrete NVIDIA or AMD GPU, CPU or Mac Silicon, And you'll receive special priority support. 2.7 beta is the best you can have with 30+ extra features than the open source version.
 
###### These Pre-builts are perfect for non-technical users or those who don't have time to, or can't manually install all the requirements. Just a heads-up: this is an open-source project, so you can also install it manually. 

## TLDR; Live Deepfake in just 3 Clicks
![easysteps](https://github.com/user-attachments/assets/af825228-852c-411b-b787-ffd9aac72fc6)
1. Select a face
2. Select which camera to use
3. Press live!

## Features & Uses - Everything is in real-time

### Mouth Mask

**Retain your original mouth for accurate movement using Mouth Mask**

<p align="center">
  <img src="media/ludwig.gif" alt="resizable-gif">
</p>

### Face Mapping

**Use different faces on multiple subjects simultaneously**

<p align="center">
  <img src="media/streamers.gif" alt="face_mapping_source">
</p>

### Your Movie, Your Face

**Watch movies with any face in real-time**

<p align="center">
  <img src="media/movie.gif" alt="movie">
</p>

### Live Show

**Run Live shows and performances**

<p align="center">
  <img src="media/live_show.gif" alt="show">
</p>

### Memes

**Create Your Most Viral Meme Yet**

<p align="center">
  <img src="media/meme.gif" alt="show" width="450"> 
  <br>
  <sub>Created using Many Faces feature in Deep-Live-Cam</sub>
</p>

### Omegle

**Surprise people on Omegle**

<p align="center">
  <video src="https://github.com/user-attachments/assets/2e9b9b82-fa04-4b70-9f56-b1f68e7672d0" width="450" controls></video>
</p>

## Installation (Manual)

**Please be aware that the installation requires technical skills and is not for beginners. Consider downloading the quickstart version.**

<details>
<summary>Click to see the process</summary>

### Installation

This is more likely to work on your computer but will be slower as it utilizes the CPU.

**1. Set up Your Platform**

-   Python (3.11 recommended)
-   pip
-   git
-   [ffmpeg](https://www.youtube.com/watch?v=OlNWCpFdVMA) - ```iex (irm ffmpeg.tc.ht)```
-   [Visual Studio 2022 Runtimes (Windows)](https://visualstudio.microsoft.com/visual-cpp-build-tools/)

**2. Clone the Repository**

```bash
git clone https://github.com/hacksider/Deep-Live-Cam.git
cd Deep-Live-Cam
```

**3. Download the Models**

1. [GFPGANv1.4](https://huggingface.co/hacksider/deep-live-cam/resolve/main/GFPGANv1.4.onnx)
2. [inswapper\_128\_fp16.onnx](https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx)

Place these files in the "**models**" folder.

**4. Install Dependencies**

We highly recommend using a `venv` to avoid issues.


For Windows:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
For Linux:
```bash
# Ensure you use the installed Python 3.10
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**For macOS:**

Apple Silicon (M1/M2/M3) requires specific setup:

```bash
# Install Python 3.11 (specific version is important)
brew install python@3.11

# Install tkinter package (required for the GUI)
brew install python-tk@3.10

# Create and activate virtual environment with Python 3.11
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

** In case something goes wrong and you need to reinstall the virtual environment **

```bash
# Deactivate the virtual environment
rm -rf venv

# Reinstall the virtual environment
python -m venv venv
source venv/bin/activate

# install the dependencies again
pip install -r requirements.txt

# gfpgan and basicsrs issue fix
pip install git+https://github.com/xinntao/BasicSR.git@master
pip uninstall gfpgan -y
pip install git+https://github.com/TencentARC/GFPGAN.git@master
```

**Run:** If you don't have a GPU, you can run Deep-Live-Cam using `python run.py`. Note that initial execution will download models (~300MB).

### GPU Acceleration

**CUDA Execution Provider (Nvidia)**

1. Install [CUDA Toolkit 12.8.0](https://developer.nvidia.com/cuda-12-8-0-download-archive)
2. Install [cuDNN v8.9.7 for CUDA 12.x](https://developer.nvidia.com/rdp/cudnn-archive) (required for onnxruntime-gpu):
   - Download cuDNN v8.9.7 for CUDA 12.x
   - Make sure the cuDNN bin directory is in your system PATH
3. Install dependencies:

```bash
pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip uninstall onnxruntime onnxruntime-gpu
pip install onnxruntime-gpu==1.21.0
```

3. Usage:

```bash
python run.py --execution-provider cuda
```

**CoreML Execution Provider (Apple Silicon)**

Apple Silicon (M1/M2/M3) specific installation:

1. Make sure you've completed the macOS setup above using Python 3.10.
2. Install dependencies:

```bash
pip uninstall onnxruntime onnxruntime-silicon
pip install onnxruntime-silicon==1.13.1
```

3. Usage (important: specify Python 3.10):

```bash
python3.10 run.py --execution-provider coreml
```

**Important Notes for macOS:**
- You **must** use Python 3.10, not newer versions like 3.11 or 3.13
- Always run with `python3.10` command not just `python` if you have multiple Python versions installed
- If you get error about `_tkinter` missing, reinstall the tkinter package: `brew reinstall python-tk@3.10`
- If you get model loading errors, check that your models are in the correct folder
- If you encounter conflicts with other Python versions, consider uninstalling them:
  ```bash
  # List all installed Python versions
  brew list | grep python
  
  # Uninstall conflicting versions if needed
  brew uninstall --ignore-dependencies python@3.11 python@3.13
  
  # Keep only Python 3.11
  brew cleanup
  ```

**CoreML Execution Provider (Apple Legacy)**

1. Install dependencies:

```bash
pip uninstall onnxruntime onnxruntime-coreml
pip install onnxruntime-coreml==1.21.0
```

2. Usage:

```bash
python run.py --execution-provider coreml
```

**DirectML Execution Provider (Windows)**

1. Install dependencies:

```bash
pip uninstall onnxruntime onnxruntime-directml
pip install onnxruntime-directml==1.21.0
```

2. Usage:

```bash
python run.py --execution-provider directml
```

**OpenVINO™ Execution Provider (Intel)**

1. Install dependencies:

```bash
pip uninstall onnxruntime onnxruntime-openvino
pip install onnxruntime-openvino==1.21.0
```

2. Usage:

```bash
python run.py --execution-provider openvino
```
</details>

## Usage

**1. Image/Video Mode**

-   Execute `python run.py`.
-   Choose a source face image and a target image/video.
-   Click "Start".
-   The output will be saved in a directory named after the target video.

**2. Webcam Mode**

-   Execute `python run.py`.
-   Select a source face image.
-   Click "Live".
-   Wait for the preview to appear (10-30 seconds).
-   Use a screen capture tool like OBS to stream.
-   To change the face, select a new source image.

## Download all models in this huggingface link
- [**Download models here**](https://huggingface.co/hacksider/deep-live-cam/tree/main)

## Command Line Arguments (Unmaintained)

```
options:
  -h, --help                                               show this help message and exit
  -s SOURCE_PATH, --source SOURCE_PATH                     select a source image
  -t TARGET_PATH, --target TARGET_PATH                     select a target image or video
  -o OUTPUT_PATH, --output OUTPUT_PATH                     select output file or directory
  --frame-processor FRAME_PROCESSOR [FRAME_PROCESSOR ...]  frame processors (choices: face_swapper, face_enhancer, ...)
  --keep-fps                                               keep original fps
  --keep-audio                                             keep original audio
  --keep-frames                                            keep temporary frames
  --many-faces                                             process every face
  --map-faces                                              map source target faces
  --mouth-mask                                             mask the mouth region
  --video-encoder {libx264,libx265,libvpx-vp9}             adjust output video encoder
  --video-quality [0-51]                                   adjust output video quality
  --live-mirror                                            the live camera display as you see it in the front-facing camera frame
  --live-resizable                                         the live camera frame is resizable
  --max-memory MAX_MEMORY                                  maximum amount of RAM in GB
  --execution-provider {cpu} [{cpu} ...]                   available execution provider (choices: cpu, ...)
  --execution-threads EXECUTION_THREADS                    number of execution threads
  -v, --version                                            show program's version number and exit
```

Looking for a CLI mode? Using the -s/--source argument will make the run program in cli mode.

## Press

 - [**Ars Technica**](https://arstechnica.com/information-technology/2024/08/new-ai-tool-enables-real-time-face-swapping-on-webcams-raising-fraud-concerns/) - *"Deep-Live-Cam goes viral, allowing anyone to become a digital doppelganger"*
 - [**Yahoo!**](https://www.yahoo.com/tech/ok-viral-ai-live-stream-080041056.html) - *"OK, this viral AI live stream software is truly terrifying"*
 - [**CNN Brasil**](https://www.cnnbrasil.com.br/tecnologia/ia-consegue-clonar-rostos-na-webcam-entenda-funcionamento/) - *"AI can clone faces on webcam; understand how it works"*
 - [**Bloomberg Technoz**](https://www.bloombergtechnoz.com/detail-news/71032/kenalan-dengan-teknologi-deep-live-cam-bisa-jadi-alat-menipu) - *"Get to know Deep Live Cam technology, it can be used as a tool for deception."*
 - [**TrendMicro**](https://www.trendmicro.com/vinfo/gb/security/news/cyber-attacks/ai-vs-ai-deepfakes-and-ekyc) - *"AI vs AI: DeepFakes and eKYC"*
 - [**PetaPixel**](https://petapixel.com/2024/08/14/deep-live-cam-deepfake-ai-tool-lets-you-become-anyone-in-a-video-call-with-single-photo-mark-zuckerberg-jd-vance-elon-musk/) - *"Deepfake AI Tool Lets You Become Anyone in a Video Call With Single Photo"*
 - [**SomeOrdinaryGamers**](https://www.youtube.com/watch?time_continue=1074&v=py4Tc-Y8BcY) - *"That's Crazy, Oh God. That's Fucking Freaky Dude... That's So Wild Dude"*
 - [**IShowSpeed**](https://www.youtube.com/live/mFsCe7AIxq8?feature=shared&t=2686) - *"Alright look look look, now look chat, we can do any face we want to look like chat"*
 - [**TechLinked (Linus Tech Tips)**](https://www.youtube.com/watch?v=wnCghLjqv3s&t=551s) - *"They do a pretty good job matching poses, expression and even the lighting"*
 - [**IShowSpeed**](https://youtu.be/JbUPRmXRUtE?t=3964) - *"What the F***! Why do I look like Vinny Jr? I look exactly like Vinny Jr!? No, this shit is crazy! Bro This is F*** Crazy!"*


## Credits

-   [ffmpeg](https://ffmpeg.org/): for making video-related operations easy
-   [Henry](https://github.com/henryruhs): One of the major contributor in this repo
-   [deepinsight](https://github.com/deepinsight): for their [insightface](https://github.com/deepinsight/insightface) project which provided a well-made library and models. Please be reminded that the [use of the model is for non-commercial research purposes only](https://github.com/deepinsight/insightface?tab=readme-ov-file#license).
-   [havok2-htwo](https://github.com/havok2-htwo): for sharing the code for webcam
-   [GosuDRM](https://github.com/GosuDRM): for the open version of roop
-   [pereiraroland26](https://github.com/pereiraroland26): Multiple faces support
-   [vic4key](https://github.com/vic4key): For supporting/contributing to this project
-   [kier007](https://github.com/kier007): for improving the user experience
-   [qitianai](https://github.com/qitianai): for multi-lingual support
-   [laurigates](https://github.com/laurigates): Decoupling stuffs to make everything faster!
-   and [all developers](https://github.com/hacksider/Deep-Live-Cam/graphs/contributors) behind libraries used in this project.
-   Footnote: Please be informed that the base author of the code is [s0md3v](https://github.com/s0md3v/roop)
-   All the wonderful users who helped make this project go viral by starring the repo ❤️

[![Stargazers](https://reporoster.com/stars/hacksider/Deep-Live-Cam)](https://github.com/hacksider/Deep-Live-Cam/stargazers)

## Contributions

![Alt](https://repobeats.axiom.co/api/embed/fec8e29c45dfdb9c5916f3a7830e1249308d20e1.svg "Repobeats analytics image")

## Stars to the Moon 🚀

<a href="https://star-history.com/#hacksider/deep-live-cam&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=hacksider/deep-live-cam&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=hacksider/deep-live-cam&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=hacksider/deep-live-cam&type=Date" />
 </picture>
</a>
