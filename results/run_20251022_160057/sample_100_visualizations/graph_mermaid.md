graph TD
    06a197b5{"Nasser is a leader of a country that in ..."}
    style 06a197b5 fill:#cce5ff
    6954b6e3["Which country did Nasser lead? ✓"]
    style 6954b6e3 fill:#ccffcc
    0d6dff3a["Which empire conquered [the country led ... ✓"]
    style 0d6dff3a fill:#ccffcc
    3e6f7bbd["Who was the emperor of [the empire that ... ✓"]
    style 3e6f7bbd fill:#ccffcc
    ca189252["Who was the mother of [the emperor who r... ✓"]
    style ca189252 fill:#ccffcc
    06a197b5 --> 6954b6e3
    06a197b5 --> 0d6dff3a
    6954b6e3 -.->|uses answer| 0d6dff3a
    06a197b5 --> 3e6f7bbd
    0d6dff3a -.->|uses answer| 3e6f7bbd
    06a197b5 --> ca189252
    3e6f7bbd -.->|uses answer| ca189252