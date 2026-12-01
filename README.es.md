# LambdaModels

Español · [English](README.md)

**LambdaModels** es la librería independiente de modelado científico del ecosistema SimpleLambda. Proporciona arquitecturas de redes neuronales en PyTorch, estimadores clásicos de aprendizaje automático, algoritmos de clustering, preprocesamiento componible, distancias, kernels, similitudes, transporte óptimo Fused Gromov-Wasserstein (FGW), árboles de fusión topológicos y calibración de incertidumbre.

LambdaModels funciona de forma completamente independiente de `LambdaForge` (infraestructura de investigación, trabajos y HPO) y `LambdaTrain` (bucles de entrenamiento, pérdidas generales y optimización).

## Principios clave

- **Interoperabilidad nativa**: Los modelos neuronales son módulos `torch.nn.Module` nativos (`NeuralModel`). Los modelos clásicos usan `scikit-learn` (y opcionalmente `XGBoost`, `LightGBM`, `CatBoost`) sin requerir PyTorch.
- **Dependencias opcionales e importaciones diferidas**: La instalación ligera (`numpy`, `PyYAML`, `jsonschema`) permite descubrir el catálogo (194 componentes), inspeccionar esquemas, validar configuraciones YAML/JSON y ejecutar topología, calibración empírica nula y preprocesamiento básico sin cargar PyTorch ni scikit-learn.
- **Configuración unificada**: Construcción directa en Python, dataclasses tipados (`MLPConfig`, `HiddenLayerConfig`) y configuración declarativa YAML/JSON comparten el mismo validador.
- **Persistencia segura**: Separa la configuración en JSON y el manifiesto SHA-256 (`lambdamodels-artifact-v3` / `arch-fp-v2`) del estado aprendido (`safetensors` / `weights_only=True` en PyTorch, `skops` con aprobación explícita de tipos en modelos clásicos, JSON canónico en componentes con estado).

## Documentación

- [Guía de interoperabilidad](docs/INTEROPERABILITY.md)
- [API pública y política de compatibilidad](docs/PUBLIC_API_AND_COMPATIBILITY.md)
- [Matriz de migración desde LambdaForge](docs/migration/MIGRATION_MATRIX.md)
