from .cli import main, parse_args


def entrypoint() -> None:
    main(parse_args())


if __name__ == "__main__":
    entrypoint()
