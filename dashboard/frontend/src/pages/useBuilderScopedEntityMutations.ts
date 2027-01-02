import { useCallback, type Dispatch, type SetStateAction } from "react";

import * as dslMutations from "@/lib/dslMutations";
import type { RouteInput } from "@/lib/dslMutations";
import { useDSLStore } from "@/stores/dslStore";
import type { DslMutationOutcome } from "@/stores/dslStoreTypes";
import type { DSLFieldObject } from "@/types/dsl";

import { mutateBuilderRecipeSource } from "./builderPageRoutingScopeSupport";
import type { EntityKind, Selection } from "./builderPageTypes";

type BlockKey = [
  construct: Parameters<typeof dslMutations.findBlock>[1],
  subType: string | null,
  name: string,
];

interface BuilderScopedEntityMutationOptions {
  recipeName: string | null;
  setAddingEntity: Dispatch<SetStateAction<EntityKind | null>>;
  setSelection: Dispatch<SetStateAction<Selection | null>>;
}

export const useBuilderScopedEntityMutations = ({
  recipeName,
  setAddingEntity,
  setSelection,
}: BuilderScopedEntityMutationOptions) => {
  // The mutation returns null when its target is not in the program. The source then stays as
  // written: putting a recipe's program back can move a comment even when nothing was edited.
  const applyRoutingMutation = useCallback(
    (mutation: (source: string) => string | null): DslMutationOutcome => {
      const store = useDSLStore.getState();
      let found = false;
      const nextSource = mutateBuilderRecipeSource(store.dslSource, recipeName, (source) => {
        const mutated = mutation(source);
        found = mutated !== null;
        return mutated ?? source;
      });
      if (!found) return "not-found";
      if (nextSource === store.dslSource) return "unchanged";
      store.setDslSource(nextSource);
      if (store.compilerReady) store.parseAST();
      return "applied";
    },
    [recipeName],
  );

  const mutateBlock = useCallback(
    ([construct, subType, name]: BlockKey, mutation: (source: string) => string) =>
      applyRoutingMutation((source) =>
        dslMutations.findBlock(source, construct, subType, name) ? mutation(source) : null,
      ),
    [applyRoutingMutation],
  );

  const handleDeleteEntity = useCallback(
    (kind: EntityKind, name: string, subType?: string) => {
      let outcome: DslMutationOutcome = "not-found";
      switch (kind) {
        case "model":
          outcome = useDSLStore.getState().deleteModel(name);
          break;
        case "signal":
          if (subType) {
            outcome = mutateBlock(["SIGNAL", subType, name], (source) =>
              dslMutations.deleteSignal(source, subType, name),
            );
          }
          break;
        case "projection-partition":
          outcome = mutateBlock(["PROJECTION", "partition", name], (source) =>
            dslMutations.deleteProjectionPartition(source, name),
          );
          break;
        case "projection-score":
          outcome = mutateBlock(["PROJECTION", "score", name], (source) =>
            dslMutations.deleteProjection(source, "score", name),
          );
          break;
        case "projection-mapping":
          outcome = mutateBlock(["PROJECTION", "mapping", name], (source) =>
            dslMutations.deleteProjection(source, "mapping", name),
          );
          break;
        case "route":
          outcome = mutateBlock(["ROUTE", null, name], (source) =>
            dslMutations.deleteRoute(source, name),
          );
          break;
        case "plugin":
          if (subType) {
            outcome = mutateBlock(["PLUGIN", subType, name], (source) =>
              dslMutations.deletePlugin(source, name, subType),
            );
          }
          break;
      }
      setSelection(null);
      return outcome;
    },
    [mutateBlock, setSelection],
  );

  const handleUpdateModelFields = useCallback(
    (name: string, fields: DSLFieldObject) => useDSLStore.getState().mutateModel(name, fields),
    [],
  );

  const handleAddModel = useCallback(
    (name: string, fields: DSLFieldObject) => {
      useDSLStore.getState().addModel(name, fields);
      setSelection({ kind: "model", name });
      setAddingEntity(null);
    },
    [setAddingEntity, setSelection],
  );

  const handleUpdateSignalFields = useCallback(
    (signalType: string, name: string, fields: DSLFieldObject) =>
      mutateBlock(["SIGNAL", signalType, name], (source) =>
        dslMutations.updateSignal(source, signalType, name, fields),
      ),
    [mutateBlock],
  );

  const handleUpdatePluginFields = useCallback(
    (name: string, pluginType: string, fields: DSLFieldObject) =>
      mutateBlock(["PLUGIN", pluginType, name], (source) =>
        dslMutations.updatePlugin(source, name, pluginType, fields),
      ),
    [mutateBlock],
  );

  const handleUpdateProjectionPartitionFields = useCallback(
    (name: string, fields: DSLFieldObject) =>
      mutateBlock(["PROJECTION", "partition", name], (source) =>
        dslMutations.updateProjectionPartition(source, name, fields),
      ),
    [mutateBlock],
  );

  const handleUpdateProjectionScoreFields = useCallback(
    (name: string, fields: DSLFieldObject) =>
      mutateBlock(["PROJECTION", "score", name], (source) =>
        dslMutations.updateProjection(source, "score", name, fields),
      ),
    [mutateBlock],
  );

  const handleUpdateProjectionMappingFields = useCallback(
    (name: string, fields: DSLFieldObject) =>
      mutateBlock(["PROJECTION", "mapping", name], (source) =>
        dslMutations.updateProjection(source, "mapping", name, fields),
      ),
    [mutateBlock],
  );

  // An entity is not written when its recipe is not found; the create form then stays open.
  const addEntity = useCallback(
    (selection: Selection, mutation: (source: string) => string) => {
      const outcome = applyRoutingMutation(mutation);
      if (outcome !== "not-found") {
        setSelection(selection);
        setAddingEntity(null);
      }
      return outcome;
    },
    [applyRoutingMutation, setAddingEntity, setSelection],
  );

  const handleAddSignal = useCallback(
    (signalType: string, name: string, fields: DSLFieldObject) =>
      addEntity({ kind: "signal", name, signalType }, (source) =>
        dslMutations.addSignal(source, signalType, name, fields),
      ),
    [addEntity],
  );

  const handleAddPlugin = useCallback(
    (name: string, pluginType: string, fields: DSLFieldObject) =>
      addEntity({ kind: "plugin", name }, (source) =>
        dslMutations.addPlugin(source, name, pluginType, fields),
      ),
    [addEntity],
  );

  const handleAddProjectionPartition = useCallback(
    (name: string, fields: DSLFieldObject) =>
      addEntity({ kind: "projection-partition", name }, (source) =>
        dslMutations.addProjectionPartition(source, name, fields),
      ),
    [addEntity],
  );

  const handleAddProjectionScore = useCallback(
    (name: string, fields: DSLFieldObject) =>
      addEntity({ kind: "projection-score", name }, (source) =>
        dslMutations.addProjection(source, "score", name, fields),
      ),
    [addEntity],
  );

  const handleAddProjectionMapping = useCallback(
    (name: string, fields: DSLFieldObject) =>
      addEntity({ kind: "projection-mapping", name }, (source) =>
        dslMutations.addProjection(source, "mapping", name, fields),
      ),
    [addEntity],
  );

  const handleUpdateRoute = useCallback(
    (name: string, input: RouteInput) =>
      mutateBlock(["ROUTE", null, name], (source) => dslMutations.updateRoute(source, name, input)),
    [mutateBlock],
  );

  const handleAddRoute = useCallback(
    (name: string, input: RouteInput) =>
      addEntity({ kind: "route", name }, (source) => dslMutations.addRoute(source, name, input)),
    [addEntity],
  );

  return {
    handleAddModel,
    handleAddPlugin,
    handleAddProjectionMapping,
    handleAddProjectionPartition,
    handleAddProjectionScore,
    handleAddRoute,
    handleAddSignal,
    handleDeleteEntity,
    handleUpdateModelFields,
    handleUpdatePluginFields,
    handleUpdateProjectionMappingFields,
    handleUpdateProjectionPartitionFields,
    handleUpdateProjectionScoreFields,
    handleUpdateRoute,
    handleUpdateSignalFields,
  };
};
