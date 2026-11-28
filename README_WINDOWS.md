
# Image Filter GUI — Windows Setup

## 1. Install MSYS2

Download MSYS2:

https://www.msys2.org/

Install it using the default location:

`C:\msys64`

## 2. Update MSYS2

Open the **MSYS2 UCRT64** terminal and run:

```bash
pacman -Syu
```

If the terminal closes, reopen MSYS2 UCRT64 and run the command again if needed.

## 3. Install required packages

In the MSYS2 UCRT64 terminal, run:

```bash
pacman -S --needed base-devel git mingw-w64-ucrt-x86_64-toolchain mingw-w64-ucrt-x86_64-glfw
```

## 4. Download the project

In the MSYS2 UCRT64 terminal, run:

```bash
cd /c/Users/YOUR_USERNAME/Documents
```

Replace `YOUR_USERNAME` with your Windows username.

Clone the project:

```bash
git clone -b thread-scaling https://github.com/YasinKone/Parallel-imager-filter.git
```

Enter the project folder:

```bash
cd Parallel-imager-filter
```

## 5. Download GUI dependencies

Run:

```bash
cmd.exe /c setup_windows.bat
```

This downloads Dear ImGui and ImPlot.

## 6. Compile the GUI

In the MSYS2 UCRT64 terminal, run:

```bash
make -f Makefile.gui.win
```

If compilation succeeds, the executable will be:

`image_filter_gui.exe`

## 7. Run the GUI

Run:

```bash
./image_filter_gui.exe
```

The image filtering GUI should open.

## Troubleshooting

- Make sure you opened **MSYS2 UCRT64**, not MSYS or MINGW64.
- Make sure all required packages were installed.
- Make sure you are inside the `Parallel-imager-filter` project folder.
- If compilation fails, share the complete error output.
