<?php

namespace Ubxty\AzureAi\Tests;

use Orchestra\Testbench\TestCase as OrchestraTestCase;
use Ubxty\AzureAi\AzureAiServiceProvider;
use Ubxty\AzureAi\Facades\Azure;

abstract class TestCase extends OrchestraTestCase
{
    protected function getPackageProviders($app): array
    {
        return [
            AzureAiServiceProvider::class,
        ];
    }

    protected function getPackageAliases($app): array
    {
        return [
            'Azure' => Azure::class,
        ];
    }

    protected function defineEnvironment($app): void
    {
        $app['config']->set('core-ai.azure_ai', $this->getTestConfig());
    }

    protected function getTestConfig(): array
    {
        return [
            'default' => 'default',
            'connections' => [
                'default' => [
                    'keys' => [
                        [
                            'label'       => 'Primary',
                            'api_key'     => 'test-azure-api-key',
                            'endpoint'    => 'https://example-resource.openai.azure.com',
                            'api_version' => '2024-10-21',
                        ],
                    ],
                ],
            ],
            'retry' => [
                'max_retries' => 1,
                'base_delay' => 1,
            ],
            'limits' => [
                'daily' => 10.00,
                'monthly' => 100.00,
            ],
            'cache' => [
                'models_ttl' => 0,
            ],
            'defaults' => [
                'max_tokens' => 4096,
                'temperature' => 0.7,
                'model' => 'gpt-image-1',
                'image_model' => 'gpt-image-1',
            ],
            'aliases' => [],
            'models' => [],
            'logging' => [
                'enabled' => false,
                'channel' => 'stack',
            ],
            'health_check' => [
                'enabled' => false,
                'path' => '/health/azure-openai',
                'middleware' => [],
            ],
        ];
    }
}
