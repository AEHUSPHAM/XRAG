graph TD
    7a01a857{"What is the seat of the county sharing a..."}
    style 7a01a857 fill:#cce5ff
    019dc2cf["In which county is Valley New School loc... ✓"]
    style 019dc2cf fill:#ccffcc
    58d04e9b["What are the counties that share a borde... ✗"]
    style 58d04e9b fill:#ffcccc
    38fa938c["What is the seat of [a bordering county]... ✓"]
    style 38fa938c fill:#ccffcc
    7a01a857 --> 019dc2cf
    7a01a857 --> 58d04e9b
    019dc2cf -.->|uses answer| 58d04e9b
    7a01a857 --> 38fa938c
    019dc2cf -.->|uses answer| 38fa938c