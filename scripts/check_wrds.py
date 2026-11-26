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

        for library in ["crsp", "crsp_a_stock"]:
            tables = connection.list_tables(library=library)

            relevant_tables = [
                table
                for table in tables
                if any(
                    keyword in table.lower()
                    for keyword in [
                        "dsf",
                        "stocknames",
                        "stkdly",
                        "securityinfo",
                    ]
                )
            ]

            print(f"\nRelevant tables in {library}:")
            for table in relevant_tables:
                print(table)

        tables_to_inspect = [
            "stkdlysecurityprimarydata",
            "stksecurityinfohist",
        ]

        for table in tables_to_inspect:
            print(f"\nColumns in crsp.{table}:")

            columns = connection.describe_table(
                library="crsp",
                table=table,
            )

            print(columns.to_string(index=False))
            
    finally:
        connection.close()


if __name__ == "__main__":
    main()