def read_text(path, errors="strict", newline=None):
    last_error = None
    # @LebedevIV (#2850): strip a Windows UTF-8 BOM before trying legacy encodings.
    for encoding in ("utf-8-sig", None, "gbk"):
        try:
            kwargs = {"errors": "strict", "newline": newline}
            if encoding is not None:
                kwargs["encoding"] = encoding
            with open(path, "r", **kwargs) as file:
                return file.read()
        except UnicodeDecodeError as error:
            last_error = error
    if errors != "strict":
        with open(path, "r", encoding="gbk", errors=errors, newline=newline) as file:
            return file.read()
    raise last_error
