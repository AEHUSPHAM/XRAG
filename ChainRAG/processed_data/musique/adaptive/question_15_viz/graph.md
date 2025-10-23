graph TD
    788709fc{"What is the name of the famous bridge lo..."}
    style 788709fc fill:#cce5ff
    47260f72["What is the name of the musical composit... ✓"]
    style 47260f72 fill:#ccffcc
    a5d34dc4["Who composed Nulla in mundo pax sincera? ✓"]
    style a5d34dc4 fill:#ccffcc
    9493bdf4["What is the birthplace of [the composer ... ✗"]
    style 9493bdf4 fill:#ffcccc
    0520f6e5["What is the name of the famous bridge lo... ✓"]
    style 0520f6e5 fill:#ccffcc
    788709fc --> 47260f72
    788709fc --> a5d34dc4
    788709fc --> 9493bdf4
    47260f72 -.->|uses answer| 9493bdf4
    788709fc --> 0520f6e5
    9493bdf4 -.->|uses answer| 0520f6e5