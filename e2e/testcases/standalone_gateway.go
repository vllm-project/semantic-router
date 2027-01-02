package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes"
	"sigs.k8s.io/yaml"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// The standalone profile's Router, its config and the models it serves.
const (
	standaloneNamespace     = "vllm-semantic-router-system"
	standaloneRouter        = "semantic-router"
	standaloneConfigMap     = "semantic-router-config"
	standalonePrimaryModel  = "primary-model"
	standaloneFallbackModel = "fallback-model"
	standaloneDefaultRoute  = "standalone_default"
	standaloneFailoverRoute = "standalone_failover"
	standaloneFailoverQuery = "standalonefailover: which model answers?"
)

const (
	standaloneManagementToken = "standalone-e2e-management-token" // #nosec G101 -- E2E fixture token
	standaloneClientKey       = "standalone-e2e-client-key"       // #nosec G101 -- E2E fixture key
	standalonePrivateModel    = "e2e-private"
)

func init() {
	pkgtestcases.Register("standalone-chart-defaults", pkgtestcases.TestCase{
		Description: "The source chart's default image is the development Router image, and that Router passes readiness",
		Tags:        []string{"standalone", "helm", "kubernetes"},
		Fn:          testStandaloneChartDefaults,
	})
	pkgtestcases.Register("standalone-chat-completions", pkgtestcases.TestCase{
		Description: "A chat completion through the standalone Router's Service is routed and served with no Envoy",
		Tags:        []string{"standalone", "gateway", "kubernetes"},
		Fn:          testStandaloneChatCompletions,
	})
	pkgtestcases.Register("standalone-models", pkgtestcases.TestCase{
		Description: "Both Router ports serve uncached model lists and show the protected entrypoint only with its client key",
		Tags:        []string{"standalone", "gateway", "kubernetes"},
		Priority:    pkgtestcases.P0,
		Fn:          testStandaloneModels,
	})
	pkgtestcases.Register("standalone-fallback", pkgtestcases.TestCase{
		Description: "A candidate whose backend refuses connections falls back to the next model in the standalone Router",
		Tags:        []string{"standalone", "gateway", "fallback", "kubernetes"},
		Fn:          testStandaloneFallback,
	})
	pkgtestcases.Register("standalone-config-rollout", pkgtestcases.TestCase{
		Description: "A ConfigMap change rolled out to the standalone Router routes new requests through the same Service",
		Tags:        []string{"standalone", "gateway", "config", "kubernetes"},
		Fn:          testStandaloneConfigRollout,
	})
}

type standaloneReply struct {
	status   int
	headers  http.Header
	model    string
	decision string
	echo     map[string]any
}

// standaloneChat sends one chat completion through a fresh port-forward to the
// profile's Service, so a case can call it again after the Pod is replaced.
func standaloneChat(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions, content string) (standaloneReply, error) {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return standaloneReply{}, err
	}
	defer session.Close()
	response, err := fixtures.DoPOSTRequest(ctx, session.HTTPClient(60*time.Second), session.URL("/v1/chat/completions"),
		fixtures.ChatCompletionsRequest{
			Model:    "vllm-sr/auto",
			Messages: []fixtures.ChatMessage{{Role: "user", Content: content}},
		})
	if err != nil {
		return standaloneReply{}, err
	}
	reply := standaloneReply{
		status:   response.StatusCode,
		headers:  response.Headers,
		model:    response.Headers.Get("x-vsr-selected-model"),
		decision: response.Headers.Get("x-vsr-selected-decision"),
	}
	if response.StatusCode != http.StatusOK {
		return reply, fmt.Errorf("chat completion status %d: %s", response.StatusCode, truncateString(string(response.Body), 400))
	}
	var payload struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := response.DecodeJSON(&payload); err != nil || len(payload.Choices) == 0 {
		return reply, fmt.Errorf("chat completion body has no choices: %s", truncateString(string(response.Body), 400))
	}
	if err := json.Unmarshal([]byte(payload.Choices[0].Message.Content), &reply.echo); err != nil {
		return reply, fmt.Errorf("the answer is not provider-mocker's echo: %s", truncateString(payload.Choices[0].Message.Content, 400))
	}
	return reply, nil
}

func (r standaloneReply) servedBy(model, decision string) error {
	if r.decision != decision || r.model != model {
		return fmt.Errorf("decision %q model %q, want %q and %q", r.decision, r.model, decision, model)
	}
	if r.echo["mock"] != "provider-mocker" || r.echo["model"] != model {
		return fmt.Errorf("the backend received model %v from %v, want %q from provider-mocker", r.echo["model"], r.echo["mock"], model)
	}
	return nil
}

// testStandaloneChartDefaults checks the Router the profile installed with no
// image overrides: it runs the chart's default image, the development image,
// and that Router reports ready through its Service.
func testStandaloneChartDefaults(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	deployment, err := client.AppsV1().Deployments(standaloneNamespace).Get(ctx, standaloneRouter, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read the Router deployment: %w", err)
	}
	containers := deployment.Spec.Template.Spec.Containers
	if len(containers) == 0 || containers[0].Image != helm.DevelopmentRouterImage {
		return fmt.Errorf("the Router runs %v, want the chart's development default %s", containerImages(containers), helm.DevelopmentRouterImage)
	}
	if !rolloutComplete(deployment) {
		return fmt.Errorf("the Router deployment is not available: %d of %d replicas", deployment.Status.AvailableReplicas, deployment.Status.Replicas)
	}
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	response, err := fixtures.DoGETRequest(ctx, session.HTTPClient(30*time.Second), session.URL("/ready"))
	if err != nil {
		return err
	}
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("GET /ready status %d: %s", response.StatusCode, truncateString(string(response.Body), 400))
	}
	return nil
}

func containerImages(containers []corev1.Container) []string {
	images := make([]string, 0, len(containers))
	for _, container := range containers {
		images = append(images, container.Image)
	}
	return images
}

func testStandaloneChatCompletions(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	reply, err := standaloneChat(ctx, client, opts, "Say hello from the standalone Router.")
	if err != nil {
		return err
	}
	if err := reply.servedBy(standalonePrimaryModel, standaloneDefaultRoute); err != nil {
		return err
	}
	// Standalone mode has no Envoy on the path.
	if server := reply.headers.Get("server"); strings.EqualFold(server, "envoy") {
		return fmt.Errorf("the response came through Envoy (server: %s)", server)
	}
	if reply.headers.Get("x-envoy-upstream-service-time") != "" {
		return fmt.Errorf("the response carries Envoy's x-envoy-upstream-service-time")
	}
	return nil
}

func testStandaloneModels(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	management, err := fixtures.OpenRouterAPISession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer management.Close()
	for _, tc := range []struct {
		caller      string
		token       string
		wantPrivate bool
	}{
		{"anonymous", "", false},
		{"management token", standaloneManagementToken, false},
		{"entrypoint key", standaloneClientKey, true},
	} {
		var headers map[string]string
		if tc.token != "" {
			headers = map[string]string{"Authorization": "Bearer " + tc.token}
		}
		if err := assertStandaloneModelListing(ctx, session, headers, tc.wantPrivate); err != nil {
			return fmt.Errorf("standalone listener (%s): %w", tc.caller, err)
		}
		if err := assertStandaloneModelListing(ctx, management, headers, tc.wantPrivate); err != nil {
			return fmt.Errorf("management port (%s): %w", tc.caller, err)
		}
	}
	return nil
}

func assertStandaloneModelListing(ctx context.Context, session *fixtures.ServiceSession, headers map[string]string, wantPrivate bool) error {
	response, err := fixtures.DoGETRequestWithHeaders(ctx, session.HTTPClient(30*time.Second), session.URL("/v1/models"), headers)
	if err != nil {
		return err
	}
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("GET /v1/models status %d: %s", response.StatusCode, truncateString(string(response.Body), 400))
	}
	if cache := response.Headers.Get("Cache-Control"); cache != "no-store" {
		return fmt.Errorf("GET /v1/models Cache-Control %q, want no-store", cache)
	}
	var list struct {
		Object string `json:"object"`
		Data   []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := response.DecodeJSON(&list); err != nil {
		return fmt.Errorf("decode /v1/models: %w", err)
	}
	if list.Object != "list" || list.Data == nil {
		return fmt.Errorf("GET /v1/models has no OpenAI model list: %s", truncateString(string(response.Body), 400))
	}
	ids := make([]string, 0, len(list.Data))
	for _, model := range list.Data {
		ids = append(ids, model.ID)
	}
	for _, want := range []string{"vllm-sr/auto", standalonePrimaryModel, standaloneFallbackModel} {
		if !slices.Contains(ids, want) {
			return fmt.Errorf("/v1/models lists %v, want %q among them", ids, want)
		}
	}
	if slices.Contains(ids, standalonePrivateModel) != wantPrivate {
		return fmt.Errorf("/v1/models lists %v, want %q visible: %t", ids, standalonePrivateModel, wantPrivate)
	}
	return nil
}

func testStandaloneFallback(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	reply, err := standaloneChat(ctx, client, opts, standaloneFailoverQuery)
	if err != nil {
		return err
	}
	if reply.decision != standaloneFailoverRoute {
		return fmt.Errorf("decision %q, want %q", reply.decision, standaloneFailoverRoute)
	}
	if reply.echo["mock"] != "provider-mocker" || reply.echo["model"] != standaloneFallbackModel {
		return fmt.Errorf("the answer came from model %v, want the fallback %q", reply.echo["model"], standaloneFallbackModel)
	}
	if path := reply.headers.Get(responsePathHeader); path != "fallback" {
		return fmt.Errorf("the response path is %q, want fallback", path)
	}
	return nil
}

// testStandaloneConfigRollout follows the chart's documented config update: a
// changed ConfigMap reaches the Router with the rollout it triggers, and the
// replacement Pod serves the Service once its /ready probe passes.
func testStandaloneConfigRollout(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	before, err := standaloneChat(ctx, client, opts, "Which model answers before the change?")
	if err != nil {
		return err
	}
	if err = before.servedBy(standalonePrimaryModel, standaloneDefaultRoute); err != nil {
		return fmt.Errorf("before the change: %w", err)
	}

	configMaps := client.CoreV1().ConfigMaps(standaloneNamespace)
	cm, err := configMaps.Get(ctx, standaloneConfigMap, metav1.GetOptions{})
	if err != nil {
		return err
	}
	var document map[string]any
	if err = yaml.Unmarshal([]byte(cm.Data["config.yaml"]), &document); err != nil {
		return fmt.Errorf("decode the Router config: %w", err)
	}
	if err = setDecisionModel(document, standaloneDefaultRoute, standaloneFallbackModel); err != nil {
		return err
	}
	changed, err := yaml.Marshal(document)
	if err != nil {
		return err
	}
	cm.Data["config.yaml"] = string(changed)
	if _, err = configMaps.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("update the Router ConfigMap: %w", err)
	}

	deployments := client.AppsV1().Deployments(standaloneNamespace)
	restart := fmt.Sprintf(`{"spec":{"template":{"metadata":{"annotations":{"kubectl.kubernetes.io/restartedAt":%q}}}}}`,
		time.Now().UTC().Format(time.RFC3339))
	if _, err = deployments.Patch(ctx, standaloneRouter, types.StrategicMergePatchType, []byte(restart), metav1.PatchOptions{}); err != nil {
		return fmt.Errorf("roll out the Router: %w", err)
	}
	if err = waitForRollout(ctx, client, standaloneNamespace, standaloneRouter, 15*time.Minute); err != nil {
		return fmt.Errorf("wait for the Router rollout: %w", err)
	}

	after, err := standaloneChat(ctx, client, opts, "Which model answers after the change?")
	if err != nil {
		return fmt.Errorf("after the rollout: %w", err)
	}
	if err := after.servedBy(standaloneFallbackModel, standaloneDefaultRoute); err != nil {
		return fmt.Errorf("after the rollout: %w", err)
	}
	return nil
}

func setDecisionModel(document map[string]any, decision, model string) error {
	recipes, _ := document["recipes"].([]any)
	var decisions []any
	for _, raw := range recipes {
		recipe, _ := raw.(map[string]any)
		list, _ := recipe["decisions"].([]any)
		decisions = append(decisions, list...)
	}
	for _, item := range decisions {
		entry, _ := item.(map[string]any)
		if entry["name"] != decision {
			continue
		}
		entry["modelRefs"] = []any{map[string]any{"model": model, "use_reasoning": false}}
		return nil
	}
	return fmt.Errorf("the Router config has no decision %q", decision)
}

// waitForRollout waits until the Deployment's controller has seen its latest
// spec and every replica is updated and available.
func waitForRollout(ctx context.Context, client *kubernetes.Clientset, namespace, name string, timeout time.Duration) error {
	return wait.PollUntilContextTimeout(ctx, 5*time.Second, timeout, true, func(ctx context.Context) (bool, error) {
		deployment, err := client.AppsV1().Deployments(namespace).Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			return false, nil
		}
		return rolloutComplete(deployment), nil
	})
}

func rolloutComplete(deployment *appsv1.Deployment) bool {
	replicas := int32(1)
	if deployment.Spec.Replicas != nil {
		replicas = *deployment.Spec.Replicas
	}
	status := deployment.Status
	return status.ObservedGeneration >= deployment.Generation &&
		status.UpdatedReplicas == replicas &&
		status.Replicas == replicas &&
		status.AvailableReplicas == replicas
}
