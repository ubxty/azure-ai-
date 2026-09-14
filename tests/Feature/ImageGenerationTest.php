<?php

namespace Ubxty\AzureAi\Tests\Feature;

use Illuminate\Support\Facades\Event;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Storage;
use Ubxty\AzureAi\Events\AzureInvoked;
use Ubxty\AzureAi\Facades\Azure;
use Ubxty\AzureAi\Tests\TestCase;
use Ubxty\CoreAi\Contracts\ImageGenerationOptions;
use Ubxty\CoreAi\Exceptions\ConfigurationException;

class ImageGenerationTest extends TestCase
{
    protected function defineEnvironment($app): void
    {
        parent::defineEnvironment($app);

        // Static catalogue entry for gpt-image-1 so capabilitiesFor() and
        // pricingFor() find it during the test.
        $app['config']->set('core-ai.azure_ai.models.gpt-image-1', [
            'name' => 'GPT-image-1',
            'provider' => 'OpenAI',
            'context_window' => 0,
            'max_tokens' => 0,
            'capabilities' => ['image_generation'],
            'input_modalities' => ['text'],
            'output_modalities' => ['image'],
            'operations' => ['generate', 'edit', 'variation'],
            'is_active' => true,
            'pricing' => [
                'price_per_image' => 0.04,
                'price_per_image_1024x1024' => 0.04,
            ],
        ]);

        $app['config']->set('core-ai.storage.disk', 'public');
        $app['config']->set('core-ai.storage.dir', 'ai-images');
    }

    public function test_generate_image_returns_persisted_envelope(): void
    {
        Storage::fake('public');

        $pngBytes = base64_encode('png-bytes');
        Http::fake([
            '*images/generations*' => Http::response([
                'created' => time(),
                'data' => [
                    ['b64_json' => $pngBytes, 'revised_prompt' => 'a foggy street at dawn'],
                ],
            ]),
        ]);

        Event::fake([AzureInvoked::class]);

        $env = Azure::generateImage('gpt-image-1', 'a foggy street at dawn');

        $this->assertSame('image/png', $env['mime']);
        $this->assertSame('gpt-image-1', $env['model_id']);
        $this->assertSame('generate', $env['operation']);
        $this->assertSame(1, $env['usage']['image_count']);
        $this->assertSame(0.04, $env['cost']);
        $this->assertSame('success', $env['status']);
        $this->assertStringStartsWith('ai-images/img-', $env['path']);
        Storage::disk('public')->assertExists($env['path']);

        Event::assertDispatched(AzureInvoked::class, function (AzureInvoked $e) {
            return $e->operation === 'generate'
                && $e->imageCount === 1
                && $e->savedPath !== null
                && $e->mimeType === 'image/png';
        });
    }

    public function test_generate_image_rejects_non_image_model(): void
    {
        // 'gpt-4o' isn't in our static catalogue so capabilitiesFor() returns []
        // and the gate fires.
        $this->expectException(ConfigurationException::class);
        $this->expectExceptionMessage('not configured for image generation');

        Azure::generateImage('gpt-4o', 'foo');
    }

    public function test_generate_image_supports_persist_false(): void
    {
        Storage::fake('public');

        $pngBytes = base64_encode('png-bytes');
        Http::fake([
            '*images/generations*' => Http::response([
                'data' => [['b64_json' => $pngBytes]],
            ]),
        ]);

        $env = Azure::generateImage('gpt-image-1', 'x', new ImageGenerationOptions(persist: false));

        $this->assertNull($env['path']);
        $this->assertNull($env['url']);
        // Storage::fake('public') never received a put().
        $this->assertSame([], Storage::disk('public')->allFiles());
    }

    public function test_edit_image_uses_multipart_post(): void
    {
        Storage::fake('public');

        $resultPng = base64_encode('edited-png');

        Http::fake([
            '*images/edits*' => Http::response([
                'data' => [['b64_json' => $resultPng]],
            ]),
        ]);

        $tmpSrc = tempnam(sys_get_temp_dir(), 'src-');
        file_put_contents($tmpSrc, 'source-png-bytes');
        $tmpMask = tempnam(sys_get_temp_dir(), 'mask-');
        file_put_contents($tmpMask, 'mask-png-bytes');

        try {
            $env = Azure::editImage('gpt-image-1', 'add a beach ball', $tmpSrc, $tmpMask);
        } finally {
            @unlink($tmpSrc);
            @unlink($tmpMask);
        }

        $this->assertSame('edit', $env['operation']);
        $this->assertSame('edited-png', Storage::disk('public')->get($env['path']));
        Http::assertSent(function ($request) {
            return str_contains($request->url(), '/images/edits');
        });
    }

    public function test_variation_image_posts_to_variations_endpoint(): void
    {
        Storage::fake('public');

        $resultPng = base64_encode('variation-png');

        Http::fake([
            '*images/variations*' => Http::response([
                'data' => [['b64_json' => $resultPng]],
            ]),
        ]);

        $tmpSrc = tempnam(sys_get_temp_dir(), 'src-');
        file_put_contents($tmpSrc, 'source-png-bytes');

        try {
            $env = Azure::variationImage('gpt-image-1', $tmpSrc);
        } finally {
            @unlink($tmpSrc);
        }

        $this->assertSame('variation', $env['operation']);
        Http::assertSent(function ($request) {
            return str_contains($request->url(), '/images/variations');
        });
    }

    public function test_response_cache_hits_on_identical_prompt(): void
    {
        Storage::fake('public');

        $pngBytes = base64_encode('png-1');
        Http::fake([
            '*images/generations*' => Http::response([
                'data' => [['b64_json' => $pngBytes]],
            ]),
        ]);

        $first = Azure::generateImage('gpt-image-1', 'a deterministic scene');
        $second = Azure::generateImage('gpt-image-1', 'a deterministic scene');

        // The second call must come from cache (latency_ms == 0) and not
        // have hit the wire a second time.
        $this->assertSame(0, $second['latency_ms']);
        $this->assertTrue($second['cached']);
        Http::assertSentCount(1);
    }

    public function test_friendly_error_for_content_filter(): void
    {
        Http::fake([
            '*' => Http::response([
                'error' => ['message' => 'content_policy_violation: blocked'],
            ], 400),
        ]);

        $this->expectException(\Ubxty\AzureAi\Exceptions\AzureException::class);

        Azure::generateImage('gpt-image-1', 'something flagged');
    }
}
