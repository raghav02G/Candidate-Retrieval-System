import docker
import docker.errors
import subprocess
import sys
import time


def setup_qdrant_docker():
    """Setup Qdrant using Docker"""
    try:
        client = docker.from_env()

        # Check if container already exists
        try:
            container = client.containers.get("qdrant")
            if container.status != "running":
                container.start()
                print("Started existing Qdrant container")
            else:
                print("Qdrant container already running")
            return True
        except docker.errors.NotFound:
            pass

        # Create and run new container
        print("Creating Qdrant container...")
        container = client.containers.run(
            "qdrant/qdrant",
            name="qdrant",
            ports={"6333/tcp": 6333, "6334/tcp": 6334},
            volumes={"qdrant_storage": {"bind": "/qdrant/storage", "mode": "rw"}},
            detach=True,
        )

        # Wait for container to be ready
        print("Waiting for Qdrant to start...")
        time.sleep(5)

        print("Qdrant container created and running!")
        print("Web UI available at: http://localhost:6333/dashboard")
        return True

    except Exception as e:
        print(f"Error setting up Qdrant with Docker: {e}")
        return False


def setup_qdrant_binary():
    """Setup Qdrant using binary installation"""
    try:
        # Download and run Qdrant binary
        subprocess.run(
            [
                "curl",
                "-L",
                "https://github.com/qdrant/qdrant/releases/latest/download/qdrant-x86_64-unknown-linux-gnu.tar.gz",
                "-o",
                "qdrant.tar.gz",
            ],
            check=True,
        )

        subprocess.run(["tar", "xzf", "qdrant.tar.gz"], check=True)

        print("Qdrant binary downloaded. Run './qdrant' to start the server")
        return True

    except subprocess.CalledProcessError as e:
        print(f"Error setting up Qdrant binary: {e}")
        return False


if __name__ == "__main__":
    print("Setting up Qdrant Vector Database...")
    print("1. Docker setup (recommended)")
    print("2. Binary setup")

    choice = input("Choose setup method (1 or 2): ").strip()

    if choice == "1":
        if setup_qdrant_docker():
            print("\n✅ Qdrant setup complete!")
            print("You can now run your CV RAG system.")
        else:
            print("\n❌ Qdrant setup failed. Try binary setup or manual installation.")
    elif choice == "2":
        if setup_qdrant_binary():
            print("\n✅ Qdrant binary downloaded!")
            print("Run './qdrant' in terminal to start the server.")
    else:
        print("Invalid choice. Please run again and choose 1 or 2.")
