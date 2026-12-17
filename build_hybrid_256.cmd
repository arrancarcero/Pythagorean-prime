@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" -O3 -arch=sm_120 --shared -Xcompiler "/MD /O2 /fp:precise" -o "%~dp0pyth_hybrid_256_sm120.dll" "%~dp0pyth_hybrid_256_sm120.cu"
exit /b %errorlevel%
