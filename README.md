# Symulacja

Projekt w języku Julia (wymaga wersji 1.13 lub nowszej z serii 1.x).

## Użycie

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # instalacja zależności
julia --project=. -e 'using Symulacja; uruchom()'     # uruchomienie
julia --project=. -e 'using Pkg; Pkg.test()'          # testy
```

## Struktura

- `Project.toml` – metadane i zależności
- `src/Symulacja.jl` – główny moduł
- `test/runtests.jl` – testy
# WindTunnel
