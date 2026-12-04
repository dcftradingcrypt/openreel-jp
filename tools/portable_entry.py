"""PyInstaller entry point; keep imports absolute in the frozen executable."""

from openreel.studio.desktop import main

if __name__ == "__main__":
    main()
