# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for meshfix: single-file windowed exe with a splash screen.
# Build from the repository root:  pyinstaller --noconfirm meshfix.spec

from PyInstaller.utils.hooks import collect_submodules

# PyVista imports vtkmodules lazily by name, so PyInstaller cannot see them.
# This is the set loaded by the full UI scenario (load, render, repair,
# selection, pick, smooth, undo/redo, place); add a module here if the UI
# starts using a VTK class from another module.
_VTK_MODULES = [
    "numpy_interface",
    "util",
    "vtkChartsCore",
    "vtkCommonColor",
    "vtkCommonCore",
    "vtkCommonDataModel",
    "vtkCommonExecutionModel",
    "vtkCommonMath",
    "vtkCommonMisc",
    "vtkCommonSystem",
    "vtkCommonTransforms",
    "vtkFiltersCore",
    "vtkFiltersGeneral",
    "vtkFiltersPython",
    "vtkFiltersSources",
    "vtkIOCore",
    "vtkIOImage",
    "vtkImagingCore",
    "vtkImagingMath",
    "vtkImagingSources",
    "vtkInteractionStyle",
    "vtkInteractionWidgets",
    "vtkParallelCore",
    "vtkPythonContext2D",
    "vtkRenderingAnnotation",
    "vtkRenderingContext2D",
    "vtkRenderingContextOpenGL2",
    "vtkRenderingCore",
    "vtkRenderingFreeType",
    "vtkRenderingHyperTreeGrid",
    "vtkRenderingLabel",
    "vtkRenderingMatplotlib",
    "vtkRenderingOpenGL2",
    "vtkRenderingUI",
    "vtkRenderingVolume",
    "vtkRenderingVolumeOpenGL2",
    "vtkViewsContext2D",
    "vtkViewsCore",
]

hiddenimports = [f"vtkmodules.{name}" for name in _VTK_MODULES]
hiddenimports += collect_submodules("pyvistaqt")

a = Analysis(
    ["packaging/entry.py"],
    pathex=["src"],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # pyvista/_vtk.py has `from vtk import *` under TYPE_CHECKING; the `vtk` shim
    # pulls every vtkmodules package, while runtime uses vtkmodules directly.
    excludes=["tkinter", "vtk"],
    noarchive=False,
)


# The pymeshlab hook collects build-time import libraries and sample meshes;
# neither is needed at runtime.
def _keep(entry):
    src = entry[0].replace("\\", "/").lower()
    return "/pymeshlab/tests/" not in src and not src.endswith(".lib")


a.datas = [e for e in a.datas if _keep(e)]
a.binaries = [e for e in a.binaries if _keep(e)]

pyz = PYZ(a.pure)

splash = Splash(
    "packaging/splash.png",
    binaries=a.binaries,
    datas=a.datas,
    text_pos=None,
    minify_script=True,
    always_on_top=True,
)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    splash,
    splash.binaries,
    name="meshfix",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
