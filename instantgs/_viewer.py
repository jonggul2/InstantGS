import subprocess
import sys
from importlib.metadata import distributions


def main():
    for package in distributions(name="instantgs"):
        viewer = package.locate_file("instantgs/viewer/instantgs-viewer.exe")
        if viewer.is_file():
            raise SystemExit(subprocess.call([viewer, *sys.argv[1:]]))
    sys.exit("Cannot find the installed InstantGS viewer. Reinstall the instantgs package.")
