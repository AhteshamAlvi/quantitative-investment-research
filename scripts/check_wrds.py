import wrds


def main():
    connection = wrds.Connection()

    try:
        libraries = connection.list_libraries()
        crsp_libraries = [
            library
            for library in libraries
            if "crsp" in library.lower()
        ]

        print("\nCRSP libraries listed for this connection:")
        for library in crsp_libraries:
            print(library)

    finally:
        connection.close()


if __name__ == "__main__":
    main()